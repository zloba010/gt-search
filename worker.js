/* ============================================================
   WEB WORKER: загрузка Gemma 3 1B и генерация
   ============================================================ */
import { pipeline, TextStreamer, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';

// === Включаем кэширование (модель не будет качаться при перезагрузке) ===
env.useBrowserCache = true;
env.backends.onnx.wasm.numThreads = 1;

let generator = null;
let currentModelId = null;

async function getGenerator(modelId, progressCallback) {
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
        payload: { status: 'initiate', message: `Загрузка на ${device}…` }
      });

      // Для Gemma 3: WebGPU использует q4f16, WASM — int8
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
          payload: { message: 'WebGPU не сработал, переключаюсь на WASM (будет медленнее)' }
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
      await getGenerator(payload.modelId, (progress) => {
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
      const gen = await getGenerator(payload.modelId, null);

      const streamer = new TextStreamer(gen.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (chunk) => {
          self.postMessage({ status: 'stream', payload: { chunk } });
        }
      });

      // Настройки генерации: низкая температура для точности
      await gen(payload.messages, {
        max_new_tokens: payload.max_new_tokens || 512,
        do_sample: true,
        temperature: 0.3,         
        top_p: 0.9,
        repetition_penalty: 1.1,  
        streamer: streamer
      });

      self.postMessage({ status: 'done' });

    } catch (err) {
      self.postMessage({ status: 'error', payload: { message: err.message } });
    }
    return;
  }
});
