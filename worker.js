/* ============================================================
   WEB WORKER: загрузка Qwen 2.5 0.5B и генерация
   ============================================================ */
import { pipeline, TextStreamer, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';

// Для стабильной работы WASM без SharedArrayBuffer (на статическом хостинге)
env.backends.onnx.wasm.numThreads = 1;

let generator = null;
let currentModelId = null;

/* ============================================================
   ЗАГРУЗКА ПАЙПЛАЙНА (с автоматическим откатом WebGPU → WASM)
   ============================================================ */
async function getGenerator(modelId, dtype, progressCallback) {
  if (generator && currentModelId === modelId) return generator;

  // Сбрасываем предыдущий, если был
  if (generator) {
    try { await generator.dispose(); } catch (_) {}
    generator = null;
    currentModelId = null;
  }

  // Пытаемся использовать WebGPU, если доступен
  const tryDevices = ['webgpu', 'wasm'];

  for (const device of tryDevices) {
    try {
      self.postMessage({
        status: 'progress',
        payload: { status: 'initiate', message: `Пробую ${device}…` }
      });

      generator = await pipeline('text-generation', modelId, {
        dtype: dtype,
        device: device,
        progress_callback: progressCallback
      });

      currentModelId = modelId;
      return generator;

    } catch (err) {
      // Если WebGPU упал — сообщаем и пробуем WASM
      if (device === 'webgpu') {
        self.postMessage({
          status: 'fallback',
          payload: { message: 'WebGPU не сработал, переключаюсь на WASM' }
        });
      } else {
        // Если и WASM упал — это фатально
        throw new Error(`Не удалось загрузить модель ни на WebGPU, ни на WASM: ${err.message}`);
      }
    }
  }
}

/* ============================================================
   ОБРАБОТКА СООБЩЕНИЙ ОТ ОСНОВНОГО ПОТОКА
   ============================================================ */
self.addEventListener('message', async (event) => {
  const { type, payload } = event.data;

  /* ---------- Загрузка (предзагрузка) ---------- */
  if (type === 'load') {
    try {
      await getGenerator(payload.modelId, payload.dtype || 'q4', (progress) => {
        self.postMessage({ status: 'progress', payload: progress });
      });
      self.postMessage({ status: 'ready', payload: { modelId: payload.modelId } });
    } catch (err) {
      self.postMessage({ status: 'error', payload: { message: err.message } });
    }
    return;
  }

  /* ---------- Генерация ---------- */
  if (type === 'generate') {
    try {
      const gen = await getGenerator(payload.modelId, payload.dtype || 'q4', null);

      // Стример: отправляем чанки по мере генерации
      const streamer = new TextStreamer(gen.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (chunk) => {
          self.postMessage({ status: 'stream', payload: { chunk } });
        }
      });

      // Запускаем генерацию. Qwen принимает messages в формате [{role, content}]
      await gen(payload.messages, {
        max_new_tokens: payload.max_new_tokens || 512,
        do_sample: true,
        temperature: 0.7,
        top_p: 0.9,
        streamer: streamer
      });

      self.postMessage({ status: 'done' });

    } catch (err) {
      self.postMessage({ status: 'error', payload: { message: err.message } });
    }
    return;
  }
});
