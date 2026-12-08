/**
 * Copyright 2022 The MediaPipe Authors.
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

import 'jasmine';

// Placeholder for internal dependency on encodeByteArray
import {CalculatorGraphConfig} from '../../../../framework/calculator_pb';
import {
  Embedding,
  EmbeddingResult,
  FloatEmbedding,
  QuantizedEmbedding,
} from '../../../../tasks/cc/components/containers/proto/embeddings_pb';
import {
  addJasmineCustomFloatEqualityTester,
  createSpyWasmModule,
  MediapipeTasksFake,
  SpyWasmModule,
  verifyGraph,
  verifyListenersRegistered,
} from '../../../../tasks/web/core/task_runner_test_utils';
// Placeholder for internal dependency on trusted resource URL builder

import {TextEmbedder} from './text_embedder';

// The OSS JS API does not support the builder pattern.
// tslint:disable:jspb-use-builder-pattern

class TextEmbedderFake extends TextEmbedder implements MediapipeTasksFake {
  calculatorName = 'mediapipe.tasks.text.text_embedder.TextEmbedderGraph';
  graph: CalculatorGraphConfig | undefined;
  attachListenerSpies: jasmine.Spy[] = [];
  fakeWasmModule: SpyWasmModule;
  protoListener:
    | ((binaryProtos: Uint8Array, timestamp: number) => void)
    | undefined;

  constructor() {
    super(createSpyWasmModule(), /* glCanvas= */ null);
    this.fakeWasmModule = this.graphRunner
      .wasmModule as unknown as SpyWasmModule;

    this.attachListenerSpies[0] = spyOn(
      this.graphRunner,
      'attachProtoListener',
    ).and.callFake((stream, listener) => {
      expect(stream).toEqual('embeddings_out');
      this.protoListener = listener;
    });
    spyOn(this.graphRunner, 'setGraph').and.callFake((binaryGraph) => {
      this.graph = CalculatorGraphConfig.deserializeBinary(binaryGraph);
    });
  }
}

describe('TextEmbedder', () => {
  let textEmbedder: TextEmbedderFake;

  beforeEach(async () => {
    addJasmineCustomFloatEqualityTester();
    textEmbedder = new TextEmbedderFake();
    await textEmbedder.setOptions({
      baseOptions: {modelAssetBuffer: new Uint8Array([])},
    });
  });

  afterEach(() => {
    textEmbedder.close();
  });

  it('initializes graph', async () => {
    verifyGraph(textEmbedder);
    verifyListenersRegistered(textEmbedder);
  });

  it('reloads graph when settings are changed', async () => {
    await textEmbedder.setOptions({quantize: true});
    verifyGraph(textEmbedder, [['embedderOptions', 'quantize'], true]);
    verifyListenersRegistered(textEmbedder);

    await textEmbedder.setOptions({quantize: undefined});
    verifyGraph(textEmbedder, [['embedderOptions', 'quantize'], undefined]);
    verifyListenersRegistered(textEmbedder);
  });

  it('can use custom models', async () => {
    const newModel = new Uint8Array([0, 1, 2, 3, 4]);
    const newModelBase64 = Buffer.from(newModel).toString('base64');
    await textEmbedder.setOptions({
      baseOptions: {
        modelAssetBuffer: newModel,
      },
    });

    verifyGraph(
      textEmbedder,
      /* expectedCalculatorOptions= */ undefined,
      /* expectedBaseOptions= */ [
        'modelAsset',
        {
          fileContent: newModelBase64,
          fileName: undefined,
          fileDescriptorMeta: undefined,
          filePointerMeta: undefined,
        },
      ],
    );
  });

  it('combines options', async () => {
    await textEmbedder.setOptions({quantize: true});
    await textEmbedder.setOptions({l2Normalize: true});
    verifyGraph(textEmbedder, [
      'embedderOptions',
      {'quantize': true, 'l2Normalize': true},
    ]);
  });

  it('sets and clears sentencePieceModelBuffer', async () => {
    const spModel = new Uint8Array([1, 2, 3, 4]);
    const spModelBase64 = Buffer.from(spModel).toString('base64');
    await textEmbedder.setOptions({sentencePieceModelBuffer: spModel});
    verifyGraph(textEmbedder, [
      'sentencePieceModel',
      {
        fileContent: spModelBase64,
        fileName: undefined,
        fileDescriptorMeta: undefined,
        filePointerMeta: undefined,
      },
    ]);

    // Updating unrelated options preserves sentencePieceModel.
    await textEmbedder.setOptions({quantize: true});
    verifyGraph(textEmbedder, [
      'sentencePieceModel',
      {
        fileContent: spModelBase64,
        fileName: undefined,
        fileDescriptorMeta: undefined,
        filePointerMeta: undefined,
      },
    ]);

    // Explicitly setting sentencePieceModelBuffer to undefined clears it.
    await textEmbedder.setOptions({sentencePieceModelBuffer: undefined});
    verifyGraph(textEmbedder, ['sentencePieceModel', undefined]);
  });

  it('sets sentencePieceModelBuffer from stream reader', async () => {
    const spModel = new Uint8Array([5, 6, 7, 8]);
    const spModelBase64 = Buffer.from(spModel).toString('base64');
    const reader = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(spModel);
        controller.close();
      },
    }).getReader();

    await textEmbedder.setOptions({sentencePieceModelBuffer: reader});
    verifyGraph(textEmbedder, [
      'sentencePieceModel',
      {
        fileContent: spModelBase64,
        fileName: undefined,
        fileDescriptorMeta: undefined,
        filePointerMeta: undefined,
      },
    ]);
  });

  it('sets and clears sentencePieceModelPath', async () => {
    const mockBytes = new Uint8Array([9, 8, 7, 6]);
    const originalFetch = globalThis.fetch;
    const fetchSpy = jasmine
      .createSpy<typeof fetch>('fetch')
      .and.resolveTo(new Response(mockBytes, {status: 200}));
    globalThis.fetch = fetchSpy;
    try {
      await textEmbedder.setOptions({
        sentencePieceModelPath: `sp.model`,
      });
      expect(fetchSpy).toHaveBeenCalledOnceWith('sp.model');
      expect(
        textEmbedder.fakeWasmModule.FS_createDataFile,
      ).toHaveBeenCalledOnceWith(
        '/',
        'sentencepiece.model',
        mockBytes,
        /* canRead= */ true,
        /* canWrite= */ false,
        /* canOwn= */ true,
      );
      verifyGraph(textEmbedder, [
        'sentencePieceModel',
        {
          fileContent: '',
          fileName: '/sentencepiece.model',
          fileDescriptorMeta: undefined,
          filePointerMeta: undefined,
        },
      ]);

      await textEmbedder.setOptions({sentencePieceModelPath: undefined});
      expect(textEmbedder.fakeWasmModule.FS_unlink).toHaveBeenCalledWith(
        '/sentencepiece.model',
      );
      verifyGraph(textEmbedder, ['sentencePieceModel', undefined]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('unlinks WASM FS model when switching from sentencePieceModelPath to sentencePieceModelBuffer', async () => {
    const mockBytes = new Uint8Array([9, 8, 7, 6]);
    const originalFetch = globalThis.fetch;
    globalThis.fetch = jasmine
      .createSpy<typeof fetch>('fetch')
      .and.resolveTo(new Response(mockBytes, {status: 200}));
    try {
      await textEmbedder.setOptions({
        sentencePieceModelPath: `sp.model`,
      });
      textEmbedder.fakeWasmModule.FS_unlink.calls.reset();

      const spModel = new Uint8Array([1, 2, 3, 4]);
      const spModelBase64 = Buffer.from(spModel).toString('base64');
      await textEmbedder.setOptions({sentencePieceModelBuffer: spModel});
      expect(textEmbedder.fakeWasmModule.FS_unlink).toHaveBeenCalledOnceWith(
        '/sentencepiece.model',
      );
      verifyGraph(textEmbedder, [
        'sentencePieceModel',
        {
          fileContent: spModelBase64,
          fileName: undefined,
          fileDescriptorMeta: undefined,
          filePointerMeta: undefined,
        },
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('rejects when fetching sentencePieceModelPath fails without mutating embedder options', async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = jasmine
      .createSpy<typeof fetch>('fetch')
      .and.resolveTo(new Response(null, {status: 404}));
    try {
      await expectAsync(
        textEmbedder.setOptions({
          quantize: true,
          l2Normalize: true,
          sentencePieceModelPath: `missing.model`,
        }),
      ).toBeRejectedWithError(
        /Failed to fetch SentencePiece model: missing\.model \(404\)/,
      );

      // A subsequent setOptions() call should not silently apply the rejected
      // quantize/l2Normalize values.
      await textEmbedder.setOptions({});
      verifyGraph(textEmbedder, [
        'embedderOptions',
        {'quantize': undefined, 'l2Normalize': undefined},
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('throws if both sentencePieceModelPath and sentencePieceModelBuffer are set', () => {
    expect(() => {
      textEmbedder.setOptions({
        sentencePieceModelPath: `sp.model`,
        sentencePieceModelBuffer: new Uint8Array([1, 2]),
      });
    }).toThrowError(
      /Cannot set both sentencePieceModelPath and sentencePieceModelBuffer/,
    );
  });

  it('transforms results', async () => {
    const embedding = new Embedding();
    embedding.setHeadIndex(1);
    embedding.setHeadName('headName');

    const floatEmbedding = new FloatEmbedding();
    floatEmbedding.setValuesList([0.1, 0.9]);

    embedding.setFloatEmbedding(floatEmbedding);
    const resultProto = new EmbeddingResult();
    resultProto.addEmbeddings(embedding);

    // Pass the test data to our listener
    textEmbedder.fakeWasmModule._waitUntilIdle.and.callFake(() => {
      verifyListenersRegistered(textEmbedder);
      textEmbedder.protoListener!(resultProto.serializeBinary(), 1337);
    });

    // Invoke the text embedder
    const embeddingResult = textEmbedder.embed('foo');

    expect(textEmbedder.fakeWasmModule._waitUntilIdle).toHaveBeenCalled();
    expect(embeddingResult.embeddings.length).toEqual(1);
    expect(embeddingResult.embeddings[0]).toEqual({
      floatEmbedding: [0.1, 0.9],
      headIndex: 1,
      headName: 'headName',
    });
  });

  it('transforms custom quantized values', async () => {
    const embedding = new Embedding();
    embedding.setHeadIndex(1);
    embedding.setHeadName('headName');

    const quantizedEmbedding = new QuantizedEmbedding();
    const quantizedValues = new Uint8Array([1, 2, 3]);
    quantizedEmbedding.setValues(quantizedValues);

    embedding.setQuantizedEmbedding(quantizedEmbedding);
    const resultProto = new EmbeddingResult();
    resultProto.addEmbeddings(embedding);

    // Pass the test data to our listener
    textEmbedder.fakeWasmModule._waitUntilIdle.and.callFake(() => {
      verifyListenersRegistered(textEmbedder);
      textEmbedder.protoListener!(resultProto.serializeBinary(), 1337);
    });

    // Invoke the text embedder
    const embeddingsResult = textEmbedder.embed('foo');

    expect(textEmbedder.fakeWasmModule._waitUntilIdle).toHaveBeenCalled();
    expect(embeddingsResult.embeddings.length).toEqual(1);
    expect(embeddingsResult.embeddings[0]).toEqual({
      quantizedEmbedding: new Uint8Array([1, 2, 3]),
      headIndex: 1,
      headName: 'headName',
    });
  });
});
