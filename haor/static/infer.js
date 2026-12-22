// Runs the seven ONNX models on the visitor's own GPU (WebGPU) or CPU (WebAssembly).
const ORT_DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
ort.env.wasm.wasmPaths = ORT_DIST;

const floats = b64 => new Float32Array(Uint8Array.from(atob(b64), c => c.charCodeAt(0)).buffer);

function flip(data, channels, leftRight){
  const out = new Float32Array(data.length), n = 256;
  for(let c = 0; c < channels; c++)
    for(let y = 0; y < n; y++)
      for(let x = 0; x < n; x++)
        out[c*n*n + y*n + x] = data[c*n*n + (leftRight ? y*n + (n-1-x) : (n-1-y)*n + x)];
  return out;
}

// prepared = response of /api/prepare; device = 'gpu' or 'cpu'
async function runInBrowser(prepared, device, onProgress){
  const size = 3 * 256 * 256;
  const nModels = prepared.models.length;
  const all = new Float32Array(nModels * 3 * size + nModels);
  let at = 0;
  const times = [];

  for(const [i, m] of prepared.models.entries()){
    onProgress(i + 1, nModels, m.label);
    const session = await ort.InferenceSession.create(`models/${m.key}.onnx`,
      {executionProviders: [device === 'gpu' ? 'webgpu' : 'wasm']});
    const x = floats(prepared.inputs[m.input]);

    const t0 = performance.now();
    for(const view of [x, flip(x, m.channels, true), flip(x, m.channels, false)]){
      const out = await session.run({x: new ort.Tensor('float32', view, [1, m.channels, 256, 256])});
      all.set(await out.y.getData(), at);
      at += size;
    }
    const elapsed = performance.now() - t0;
    times.push(elapsed);

    await session.release();
  }

  all.set(times, at);
  return all;
}