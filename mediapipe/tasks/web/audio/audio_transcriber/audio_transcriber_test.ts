/**
 * Copyright 2026 The MediaPipe Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import {TaskLogger} from '../../../../tasks/web/core/task_logger';
import {WasmModule} from '../../../../web/graph_runner/graph_runner';
import 'jasmine';
// Placeholder for internal dependency on trusted resource URL builder
import {
  AudioTranscriber,
  AudioTranscriberOptions,
  AudioTranscriberResult,
} from './audio_transcriber';

interface AudioTranscriberInternals {
  logger?: TaskLogger;
}

function installFakeWebGpu(requestAdapter: () => Promise<unknown>): () => void {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: {gpu: {requestAdapter}},
    configurable: true,
  });
  return () => {
    if (original) {
      Object.defineProperty(globalThis, 'navigator', original);
    } else {
      delete (globalThis as unknown as Record<string, unknown>)['navigator'];
    }
  };
}

function fakeHardwareAdapter(device: unknown): unknown {
  return {
    features: new Set<string>(),
    limits: {},
    info: {vendor: 'acme', architecture: '', description: ''},
    requestDevice: () => Promise.resolve(device),
  };
}

class AudioTranscriberFake extends AudioTranscriber {
  mockModule: Record<string, jasmine.Spy>;
  readonly rawModule: Record<string, unknown>;

  static async create(
    options: AudioTranscriberOptions = {},
  ): Promise<AudioTranscriberFake> {
    const fake = new AudioTranscriberFake();
    await fake.init(options);
    return fake;
  }

  constructor() {
    const mockTranscribeResult: AudioTranscriberResult = {
      segments: [
        {
          transcript: 'Hello world from MediaPipe Web.',
          isFinal: true,
          fromTimestampMs: 0,
          toTimestampMs: 1200,
        },
      ],
      text: 'Hello world from MediaPipe Web.',
    };

    const mockStreamResult: AudioTranscriberResult = {
      segments: [
        {
          transcript: 'Finalized stream segment.',
          isFinal: true,
          fromTimestampMs: 1200,
          toTimestampMs: 2400,
        },
      ],
      text: 'Finalized stream segment.',
    };

    const module: Record<string, unknown> = {
      'FS_createDataFile': jasmine.createSpy('FS_createDataFile'),
      'FS_unlink': jasmine.createSpy('FS_unlink'),
      'createAudioTranscriber': jasmine
        .createSpy('createAudioTranscriber')
        .and.returnValue(Promise.resolve(12345)),
      'deleteAudioTranscriber': jasmine.createSpy('deleteAudioTranscriber'),
      'transcribeAudio': jasmine
        .createSpy('transcribeAudio')
        .and.returnValue(Promise.resolve(mockTranscribeResult)),
      'finishAudioTranscriberStream': jasmine
        .createSpy('finishAudioTranscriberStream')
        .and.returnValue(Promise.resolve(mockStreamResult)),
      'prewarmAudioTranscriber': jasmine
        .createSpy('prewarmAudioTranscriber')
        .and.returnValue(Promise.resolve(true)),
      'validateAudioTranscriberOptions': jasmine.createSpy(
        'validateAudioTranscriberOptions',
      ),
      '_setAutoRenderToScreen': jasmine.createSpy('_setAutoRenderToScreen'),
      '_closeGraph': jasmine.createSpy('_closeGraph'),
    };
    super(module as unknown as WasmModule, null);
    this.rawModule = module;
    this.mockModule = module as Record<string, jasmine.Spy>;
  }

  async init(options: AudioTranscriberOptions = {}): Promise<void> {
    await this.setOptions(options);
  }
}

describe('AudioTranscriber', () => {
  let transcriber: AudioTranscriberFake;
  let mockModule: Record<string, jasmine.Spy>;

  beforeEach(async () => {
    transcriber = await AudioTranscriberFake.create();
    mockModule = transcriber.mockModule;
  });

  afterEach(() => {
    if (transcriber) {
      transcriber.close();
    }
  });

  it('initializes with default options and falls back to CPU without WebGPU', () => {
    expect(transcriber).toBeDefined();
    expect(mockModule['validateAudioTranscriberOptions']).toHaveBeenCalledWith(
      16000,
      0,
      '',
      '',
    );
    expect(mockModule['createAudioTranscriber']).toHaveBeenCalledWith(
      '/model.litertlm',
      -1,
      16000,
      false,
      0,
      '',
      '',
    );
  });

  it('uses GPU when navigator.gpu offers a hardware adapter and rejects GPU when unavailable', async () => {
    const gpuDevice = {};
    const restoreGpu = installFakeWebGpu(() =>
      Promise.resolve(fakeHardwareAdapter(gpuDevice)),
    );
    try {
      const gpuTranscriber = await AudioTranscriberFake.create({
        sampleRateHz: 0,
      });
      const fakeLogger = jasmine.createSpyObj<TaskLogger>('TaskLogger', [
        'logSessionStart',
        'logSessionEnd',
        'recordCpuInputArrival',
        'recordGpuInputArrival',
        'recordInvocationEnd',
        'close',
      ]);
      (gpuTranscriber as unknown as AudioTranscriberInternals).logger =
        fakeLogger;
      expect(gpuTranscriber.rawModule['preinitializedWebGPUDevice']).toBe(
        gpuDevice,
      );
      expect(
        gpuTranscriber.mockModule['createAudioTranscriber'],
      ).toHaveBeenCalledWith('/model.litertlm', 0, 16000, false, 0, '', '');

      await gpuTranscriber.transcribe(new Float32Array([0.1, 0.2]));
      expect(fakeLogger.recordGpuInputArrival).toHaveBeenCalledWith(0);
      gpuTranscriber.close();
    } finally {
      restoreGpu();
    }

    const restoreNoGpu = installFakeWebGpu(() => Promise.resolve(null));
    try {
      const unavailableGpu = new AudioTranscriberFake();
      await expectAsync(
        unavailableGpu.init({baseOptions: {delegate: 'GPU'}}),
      ).toBeRejectedWithError(/WebGPU is not available/);
      expect(
        unavailableGpu.mockModule['FS_createDataFile'],
      ).not.toHaveBeenCalled();
    } finally {
      restoreNoGpu();
    }
  });

  it('validates options before staging models into Wasm FS', async () => {
    const modelBytes = new Uint8Array([1, 2, 3, 4]);

    const badRate = new AudioTranscriberFake();
    await expectAsync(
      badRate.init({
        baseOptions: {modelAssetBuffer: modelBytes},
        sampleRateHz: -1,
      }),
    ).toBeRejectedWithError(/sampleRateHz must be a non-negative integer/);
    expect(badRate.mockModule['FS_createDataFile']).not.toHaveBeenCalled();

    const nanRate = new AudioTranscriberFake();
    await expectAsync(
      nanRate.init({
        baseOptions: {modelAssetBuffer: modelBytes},
        sampleRateHz: Number.NaN,
      }),
    ).toBeRejectedWithError(/sampleRateHz must be a non-negative integer/);
    expect(nanRate.mockModule['FS_createDataFile']).not.toHaveBeenCalled();

    const conflict = new AudioTranscriberFake();
    await expectAsync(
      conflict.init({
        baseOptions: {
          modelAssetPath: `/model.litertlm`,
          modelAssetBuffer: modelBytes,
        },
      }),
    ).toBeRejectedWithError(/Cannot set both/);
    expect(conflict.mockModule['FS_createDataFile']).not.toHaveBeenCalled();

    const nativeValidationFailure = new AudioTranscriberFake();
    nativeValidationFailure.mockModule[
      'validateAudioTranscriberOptions'
    ].and.throwError(new Error('Invalid native option'));
    await expectAsync(
      nativeValidationFailure.init({
        baseOptions: {modelAssetBuffer: modelBytes},
        sampleRateHz: 16000,
      }),
    ).toBeRejectedWithError(/Invalid native option/);
    expect(
      nativeValidationFailure.mockModule['FS_createDataFile'],
    ).not.toHaveBeenCalled();
  });

  it('initializes with custom options and CPU delegate', async () => {
    const customTranscriber = await AudioTranscriberFake.create({
      baseOptions: {delegate: 'CPU'},
      sampleRateHz: 24000,
      enableInterimResults: true,
      modelArchitecture: 'OMNI',
      prompt: 'Custom prompt',
    });
    expect(
      customTranscriber.mockModule['validateAudioTranscriberOptions'],
    ).toHaveBeenCalledWith(24000, 1, 'Custom prompt', '');
    expect(
      customTranscriber.mockModule['createAudioTranscriber'],
    ).toHaveBeenCalledWith(
      '/model.litertlm',
      -1,
      24000,
      true,
      1,
      'Custom prompt',
      '',
    );
    customTranscriber.close();
  });

  it('forwards language option to validation and creation', async () => {
    const languageTranscriber = await AudioTranscriberFake.create({
      baseOptions: {delegate: 'CPU'},
      sampleRateHz: 16000,
      language: 'en-US',
    });
    expect(
      languageTranscriber.mockModule['validateAudioTranscriberOptions'],
    ).toHaveBeenCalledWith(16000, 0, '', 'en-US');
    expect(
      languageTranscriber.mockModule['createAudioTranscriber'],
    ).toHaveBeenCalledWith('/model.litertlm', -1, 16000, false, 0, '', 'en-US');
    languageTranscriber.close();
  });

  it('transcribes unary and streaming audio chunks and finishes stream', async () => {
    const pcm = new Float32Array([0.1, -0.1, 0.2, -0.2]);
    const unaryResult = await transcriber.transcribe(pcm);
    expect(mockModule['transcribeAudio']).toHaveBeenCalledWith(
      12345,
      pcm,
      true,
    );
    expect(unaryResult.text).toBe('Hello world from MediaPipe Web.');
    expect(unaryResult.segments.length).toBe(1);
    expect(unaryResult.segments[0].isFinal).toBeTrue();

    await transcriber.transcribeStream(pcm);
    expect(mockModule['transcribeAudio']).toHaveBeenCalledWith(
      12345,
      pcm,
      false,
    );

    const finalResult = await transcriber.finishStream();
    expect(mockModule['finishAudioTranscriberStream']).toHaveBeenCalledWith(
      12345,
    );
    expect(finalResult.text).toBe('Finalized stream segment.');
  });

  it('prewarms the underlying inference engine', async () => {
    await transcriber.prewarm();
    expect(mockModule['prewarmAudioTranscriber']).toHaveBeenCalledWith(12345);
  });

  it('deletes native pointer and unlinks model on close and throws when closed', async () => {
    transcriber.close();
    expect(mockModule['deleteAudioTranscriber']).toHaveBeenCalledWith(12345);
    expect(mockModule['FS_unlink']).toHaveBeenCalledWith('/model.litertlm');
    expect(() => transcriber.transcribe(new Float32Array([0.1]))).toThrowError(
      'AudioTranscriber is already closed.',
    );
    expect(() => transcriber.finishStream()).toThrowError(
      'AudioTranscriber is already closed.',
    );
    await expectAsync(transcriber.prewarm()).toBeRejectedWithError(
      'AudioTranscriber is already closed.',
    );
  });

  it('unlinks staged model file when createAudioTranscriber fails', async () => {
    const failing = new AudioTranscriberFake();
    failing.mockModule['createAudioTranscriber'].and.rejectWith(
      new Error('Wasm OOM'),
    );
    await expectAsync(
      failing.init({
        baseOptions: {
          modelAssetBuffer: new Uint8Array([1, 2, 3, 4]),
          delegate: 'CPU',
        },
      }),
    ).toBeRejectedWithError(/Wasm OOM/);
    expect(failing.mockModule['FS_unlink']).toHaveBeenCalledWith(
      '/model.litertlm',
    );
  });

  it('defers close until in-flight transcribe settles and cleans up mid-init close', async () => {
    let resolveTranscribe!: (res: AudioTranscriberResult) => void;
    let markStarted!: () => void;
    const transcribeStarted = new Promise<void>((resolve) => {
      markStarted = resolve;
    });
    mockModule['transcribeAudio'].and.callFake(
      () =>
        new Promise<AudioTranscriberResult>((resolve) => {
          resolveTranscribe = resolve;
          markStarted();
        }),
    );

    const pending = transcriber.transcribe(new Float32Array([0.1, 0.2]));
    await transcribeStarted;
    transcriber.close();
    expect(mockModule['deleteAudioTranscriber']).not.toHaveBeenCalled();
    expect(mockModule['_closeGraph']).not.toHaveBeenCalled();

    resolveTranscribe({segments: [], text: ''});
    await pending;
    await Promise.resolve();
    expect(mockModule['deleteAudioTranscriber']).toHaveBeenCalledWith(12345);
    expect(mockModule['FS_unlink']).toHaveBeenCalledWith('/model.litertlm');
    expect(mockModule['_closeGraph']).toHaveBeenCalledTimes(1);

    // Mid-setOptions close cleans up newly returned pointer and unlinks model.
    let resolveCreate!: (ptr: number) => void;
    let markCreateStarted!: () => void;
    const createStarted = new Promise<void>((resolve) => {
      markCreateStarted = resolve;
    });
    const midInit = new AudioTranscriberFake();
    midInit.mockModule['createAudioTranscriber'].and.callFake(
      () =>
        new Promise<number>((resolve) => {
          resolveCreate = resolve;
          markCreateStarted();
        }),
    );
    const initPromise = midInit.init({
      baseOptions: {
        modelAssetBuffer: new Uint8Array([1, 2, 3, 4]),
        delegate: 'CPU',
      },
    });
    await createStarted;
    midInit.close();
    expect(midInit.mockModule['_closeGraph']).not.toHaveBeenCalled();

    resolveCreate(99999);
    await expectAsync(initPromise).toBeRejectedWithError(/already closed/);
    await Promise.resolve();
    expect(midInit.mockModule['deleteAudioTranscriber']).toHaveBeenCalledWith(
      99999,
    );
    expect(midInit.mockModule['FS_unlink']).toHaveBeenCalledWith(
      '/model.litertlm',
    );
    expect(midInit.mockModule['_closeGraph']).toHaveBeenCalledTimes(1);
  });

  it('writes a model buffer to the Wasm filesystem and loads it by path', async () => {
    const modelBytes = new Uint8Array([10, 20, 30, 40, 50, 60, 70, 80]);
    const bufferTranscriber = await AudioTranscriberFake.create({
      baseOptions: {modelAssetBuffer: modelBytes},
      sampleRateHz: 16000,
    });
    const module = bufferTranscriber.mockModule;
    expect(module['FS_createDataFile']).toHaveBeenCalledWith(
      '/',
      'model.litertlm',
      modelBytes,
      true,
      false,
      true,
    );
    expect(module['createAudioTranscriber']).toHaveBeenCalledWith(
      '/model.litertlm',
      -1,
      16000,
      false,
      0,
      '',
      '',
    );
    bufferTranscriber.close();
  });

  it('reads a model stream into the Wasm filesystem before creation', async () => {
    const modelBytes = new Uint8Array([1, 2, 3, 4, 5, 6]);
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(modelBytes.subarray(0, 4));
        controller.enqueue(modelBytes.subarray(4));
        controller.close();
      },
    });
    const streamTranscriber = await AudioTranscriberFake.create({
      baseOptions: {modelAssetBuffer: stream.getReader()},
    });
    const module = streamTranscriber.mockModule;
    expect(module['FS_createDataFile']).toHaveBeenCalledWith(
      '/',
      'model.litertlm',
      modelBytes,
      true,
      false,
      true,
    );
    expect(module['FS_createDataFile']).toHaveBeenCalledBefore(
      module['createAudioTranscriber'],
    );
    streamTranscriber.close();
  });

  it('logs invocations and session lifecycle with TaskLogger', async () => {
    const fakeLogger = jasmine.createSpyObj<TaskLogger>('TaskLogger', [
      'logSessionStart',
      'logSessionEnd',
      'recordCpuInputArrival',
      'recordGpuInputArrival',
      'recordInvocationEnd',
      'close',
    ]);
    (transcriber as unknown as AudioTranscriberInternals).logger = fakeLogger;

    await transcriber.transcribe(new Float32Array([0.1, 0.2]));
    expect(fakeLogger.recordCpuInputArrival).toHaveBeenCalledWith(0);
    expect(fakeLogger.recordInvocationEnd).toHaveBeenCalledWith(0);

    await transcriber.finishStream();
    expect(fakeLogger.recordCpuInputArrival).toHaveBeenCalledWith(1);
    expect(fakeLogger.recordInvocationEnd).toHaveBeenCalledWith(1);

    transcriber.close();
    expect(fakeLogger.logSessionEnd).toHaveBeenCalledTimes(1);
    expect(fakeLogger.close).toHaveBeenCalledTimes(1);
  });
});
