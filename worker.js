/* ============================================================
   WEB WORKER: загрузка Qwen 2.5 0.5B и генерация
   ============================================================ */
import { pipeline, TextStreamer, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';

// === ИСПРАВЛЕНИЕ 1: Включаем кэширование ===
env.useBrowserCache = true;

// Для стабильной работы WASM
env.backends.onnx.wasm.numThreads = 1;

let generator = null;
let currentModelId = null;

async function getGenerator(modelId, dtype, progressCallback) {
  if (generator && currentModelId === modelId) return generator;

  if (generator) {
    try { await generator.dispose(); } catch (_) {}
    generator = null;
    currentModelId = null;
  }

  const tryDevices = ['webgpu', 'wasm'];

  for (const device of tryDevices) {
    try {
      self.postMessage({
        status: 'progress',
        payload: { status: 'initiate', message: `Пробую ${device}…` }
      });

      // === ИСПРАВЛЕНИЕ 2: Выбираем правильный dtype в зависимости от устройства ===
      // q4f16 для WebGPU (лучшее качество), int8 для WASM (баланс)
      const actualDtype = device === 'webgpu' ? 'q4f16' : 'int8';

      generator = await pipeline('text-generation', modelId, {
        dtype: actualDtype,
        device: device,
        progress_callback: progressCallback
      });

      currentModelId = modelId;
      return generator;

    } catch (err) {
      if (device === 'webgpu') {
        self.postMessage({
          status: 'fallback',
          payload: { message: 'WebGPU не сработал, переключаюсь на WASM' }
        });
      } else {
        throw new Error(`Не удалось загрузить модель: ${err.message}`);
      }
    }
  }
}

self.addEventListener('message', async (event) => {
  const { type, payload } = event.data;

  if (type === 'load') {
    try {
      await getGenerator(payload.modelId, null, (progress) => {
        self.postMessage({ status: 'progress', payload: progress });
      });
      self.postMessage({ status: 'ready', payload: { modelId: payload.modelId } });
    } catch (err) {
      self.postMessage({ status: 'error', payload: { message: err.message } });
    }
    return;
  }

  if (type === 'generate') {
    try {
      // Передаем modelId и ждем загрузки (если еще не загружена)
      const gen = await getGenerator(payload.modelId, null, null);

      const streamer = new TextStreamer(gen.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (chunk) => {
          self.postMessage({ status: 'stream', payload: { chunk } });
        }
      });

      // === ИСПРАВЛЕНИЕ 3: Правильные параметры генерации для 0.5B модели ===
      await gen(payload.messages, {
        max_new_tokens: payload.max_new_tokens || 512,
        do_sample: true,
        temperature: 0.3,         // Снижаем температуру для точности
        top_p: 0.9,
        repetition_penalty: 1.2,  // Боремся с повторами
        no_repeat_ngram_size: 3,  // Запрещаем повторять фразы
        streamer: streamer
      });

      self.postMessage({ status: 'done' });

    } catch (err) {
      self.postMessage({ status: 'error', payload: { message: err.message } });
    }
    return;
  }
});
