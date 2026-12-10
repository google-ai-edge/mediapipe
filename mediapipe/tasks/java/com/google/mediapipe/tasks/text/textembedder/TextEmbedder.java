// Copyright 2022 The MediaPipe Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.mediapipe.tasks.text.textembedder;

import android.content.Context;
import android.os.ParcelFileDescriptor;
import androidx.annotation.Nullable;
import com.google.auto.value.AutoValue;
import com.google.mediapipe.proto.CalculatorOptionsProto.CalculatorOptions;
import com.google.mediapipe.framework.MediaPipeException;
import com.google.mediapipe.framework.ProtoUtil;
import com.google.mediapipe.tasks.components.containers.Embedding;
import com.google.mediapipe.tasks.components.containers.proto.EmbeddingsProto;
import com.google.mediapipe.tasks.components.processors.proto.EmbedderOptionsProto;
import com.google.mediapipe.tasks.components.utils.CosineSimilarity;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.core.BaseOptionsUtils;
import com.google.mediapipe.tasks.core.Delegate;
import com.google.mediapipe.tasks.core.EmbeddingProvider;
import com.google.mediapipe.tasks.core.TaskOptions;
import com.google.mediapipe.tasks.core.proto.BaseOptionsProto;
import com.google.mediapipe.tasks.core.proto.ExternalFileProto;
import com.google.mediapipe.tasks.text.textembedder.proto.TextEmbedderGraphOptionsProto;
import java.io.File;
import java.io.IOException;
import java.util.List;
import java.util.Optional;

/**
 * Performs embedding extraction on text.
 *
 * <p>This API expects a TFLite model with (optional) <a
 * href="https://www.tensorflow.org/lite/convert/metadata">TFLite Model Metadata</a>.
 *
 * <p>Metadata is required for models with int32 input tensors because it contains the input process
 * unit for the model's Tokenizer. No metadata is required for models with string input tensors.
 *
 * <ul>
 *   <li>Input tensors
 *       <ul>
 *         <li>Three input tensors ({@code kTfLiteInt32}) of shape {@code [batch_size x
 *             bert_max_seq_len]} representing the input ids, mask ids, and segment ids. This input
 *             signature requires a Bert Tokenizer process unit in the model metadata.
 *         <li>Or one input tensor ({@code kTfLiteInt32}) of shape {@code [batch_size x
 *             max_seq_len]} representing the input ids. This input signature requires a Regex
 *             Tokenizer process unit in the model metadata.
 *         <li>Or one input tensor ({@code kTfLiteString}) that is shapeless or has shape {@code
 *             [1]} containing the input string.
 *       </ul>
 *   <li>At least one output tensor ({@code kTfLiteFloat32}/{@code kTfLiteUint8}) with shape {@code
 *       [1 x N]} where N is the number of dimensions in the produced embeddings.
 * </ul>
 */
public final class TextEmbedder implements AutoCloseable {
  private static final String TAG = TextEmbedder.class.getSimpleName();
  private final TextEmbedderExecutor executor;

  static {
    System.loadLibrary("mediapipe_tasks_jni");
    ProtoUtil.registerTypeName(
        EmbeddingsProto.EmbeddingResult.class,
        "mediapipe.tasks.components.containers.proto.EmbeddingResult");
  }

  /**
   * Creates a {@link TextEmbedder} instance from a model file and the default {@link
   * TextEmbedderOptions}.
   *
   * @param context an Android {@link Context}.
   * @param modelPath path to the text model with metadata in the assets.
   * @throws MediaPipeException if there is an error during {@link TextEmbedder} creation.
   */
  public static TextEmbedder createFromFile(Context context, String modelPath) {
    BaseOptions baseOptions = BaseOptions.builder().setModelAssetPath(modelPath).build();
    return createFromOptions(
        context, TextEmbedderOptions.builder().setBaseOptions(baseOptions).build());
  }

  /**
   * Creates a {@link TextEmbedder} instance from a model file and the default {@link
   * TextEmbedderOptions}.
   *
   * @param context an Android {@link Context}.
   * @param modelFile the text model {@link File} instance.
   * @throws IOException if an I/O error occurs when opening the tflite model file.
   * @throws MediaPipeException if there is an error during {@link TextEmbedder} creation.
   */
  public static TextEmbedder createFromFile(Context context, File modelFile) throws IOException {
    try (ParcelFileDescriptor descriptor =
        ParcelFileDescriptor.open(modelFile, ParcelFileDescriptor.MODE_READ_ONLY)) {
      BaseOptions baseOptions =
          BaseOptions.builder().setModelAssetFileDescriptor(descriptor.getFd()).build();
      return createFromOptions(
          context, TextEmbedderOptions.builder().setBaseOptions(baseOptions).build());
    }
  }

  /**
   * Creates a {@link TextEmbedder} instance from {@link TextEmbedderOptions}. Only the CPU
   * delegate is supported.
   *
   * @param context an Android {@link Context}.
   * @param options a {@link TextEmbedderOptions} instance.
   * @throws MediaPipeException if there is an error during {@link TextEmbedder} creation.
   */
  public static TextEmbedder createFromOptions(Context context, TextEmbedderOptions options) {
    // Text embedding models can produce wrong embeddings on GPU without reporting an error, so
    // only the CPU delegate is accepted for now.
    if (BaseOptionsUtils.getDelegate(options.baseOptions()) != Delegate.CPU) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.INVALID_ARGUMENT, "Only CPU delegate is supported.");
    }
    if (BaseOptionsUtils.isLiteRtLmModel(context, options.baseOptions())) {
      if (options.sentencePieceModelPath().isPresent()
          && !options.sentencePieceModelPath().get().isEmpty()) {
        throw new MediaPipeException(
            MediaPipeException.StatusCode.INVALID_ARGUMENT,
            "sentencePieceModelPath is not supported for LiteRT-LM models.");
      }
      return new TextEmbedder(createLiteRtLmExecutor(context, options));
    }
    return new TextEmbedder(createGraphExecutor(context, options));
  }

  private static TextEmbedderExecutor createGraphExecutor(
      Context context, TextEmbedderOptions options) {
    return TextEmbedderGraphExecutorImpl.create(context, options);
  }

  private TextEmbedder(TextEmbedderExecutor executor) {
    this.executor = executor;

  }

  private static TextEmbedderExecutor createLiteRtLmExecutor(
      Context context, TextEmbedderOptions options) {
    // This creates the LiteRT-LM EmbeddingEngine via reflection to avoid a hard dependency on the
    // LiteRT-LM library.
    try {
      Class.forName("com.google.ai.edge.litertlm.EmbeddingEngine");
      return Class.forName(
              "com.google.mediapipe.tasks.text.textembedder.TextEmbedderLiteRtLmExecutorImpl")
          .asSubclass(TextEmbedderExecutor.class)
          .getConstructor(Context.class, TextEmbedderOptions.class)
          .newInstance(context, options);
    } catch (ClassNotFoundException e) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.FAILED_PRECONDITION,
          "LiteRT-LM model detected, but the required com.google.ai.edge.litertlm library is"
              + " missing from the classpath. Please add the litertlm-android dependency to your"
              + " build configuration.",
          e);
    } catch (ReflectiveOperationException e) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.INTERNAL,
          "Failed to load LiteRT-LM Text Embedder integration: " + e.getMessage(),
          e);
    }
  }

  /**
   * Performs embedding extraction on the input text.
   *
   * @param inputText a {@link String} for processing.
   */
  public TextEmbedderResult embed(String inputText) {
    return executor.embed(inputText);
  }

  /**
   * Performs embedding extraction on the input text, with optional formatting support for Gecko
   * models.
   *
   * @param inputText a {@link String} for processing.
   * @param formatContext a {@link TextFormatContext} for Gecko model formatting.
   */
  public TextEmbedderResult embed(String inputText, TextFormatContext formatContext) {
    return executor.embed(inputText, formatContext);
  }

  /** Closes and cleans up the {@link TextEmbedder}. */
  @Override
  public void close() {
    executor.close();
  }

  /** Returns a {@link EmbeddingProvider} for this embedder. */
  @Nullable
  public EmbeddingProvider getProvider() {
    return new EmbeddingProvider() {
      @Override
      @Nullable
      public float[] embedContent(List<Object> content) {
        for (Object part : content) {
          if (part instanceof String) {
            TextEmbedderResult result = embed((String) part);
            if (result.embeddingResult().embeddings().isEmpty()) {
              return null;
            }
            return result.embeddingResult().embeddings().get(0).floatEmbedding();
          } else {
            return null;
          }
        }
        return null;
      }
    };
  }

  /**
   * Utility function to compute <a href="https://en.wikipedia.org/wiki/Cosine_similarity">cosine
   * similarity</a> between two {@link Embedding} objects.
   *
   * @throws IllegalArgumentException if the embeddings are of different types (float vs.
   *     quantized), have different sizes, or have an L2-norm of 0.
   */
  public static double cosineSimilarity(Embedding u, Embedding v) {
    return CosineSimilarity.compute(u, v);
  }

  /** The embedding task type, used to format input text. */
  public enum EmbeddingType {
    /** Embed text for retrieval query. */
    RETRIEVAL_QUERY,
    /** Embed text for retrieval document. */
    RETRIEVAL_DOCUMENT,
    /** Embed text for semantic similarity. */
    SEMANTIC_SIMILARITY,
    /** Embed text for classification. */
    CLASSIFICATION,
    /** Embed text for clustering. */
    CLUSTERING,
    /** Embed text for question answering. */
    QUESTION_ANSWERING,
    /** Embed text for fact verification. */
    FACT_CHECKING,
    /** Embed text for code retrieval. */
    CODE_RETRIEVAL,
  }

  /** The role of the text in the context of the embedding task. */
  public enum TextRole {
    QUERY,
    DOCUMENT,
  }

  /** Encapsulates formatting instructions for models that require it (like Gecko). */
  @AutoValue
  public abstract static class TextFormatContext {
    public abstract EmbeddingType taskType();

    public abstract Optional<String> title();

    public abstract TextRole role();

    public static Builder builder() {
      return new AutoValue_TextEmbedder_TextFormatContext.Builder().setRole(TextRole.QUERY);
    }

    /** Builder for {@link TextFormatContext}. */
    @AutoValue.Builder
    public abstract static class Builder {
      public abstract Builder setTaskType(EmbeddingType value);

      public abstract Builder setTitle(String value);

      public abstract Builder setRole(TextRole value);

      public abstract TextFormatContext build();
    }
  }

  private static String getTaskString(EmbeddingType taskType) {
    switch (taskType) {
      case RETRIEVAL_QUERY:
        return "search result";
      case SEMANTIC_SIMILARITY:
        return "sentence similarity";
      case CLASSIFICATION:
        return "classification";
      case CLUSTERING:
        return "clustering";
      case QUESTION_ANSWERING:
        return "question answering";
      case FACT_CHECKING:
        return "fact checking";
      case CODE_RETRIEVAL:
        return "code retrieval";
      case RETRIEVAL_DOCUMENT:
    }
    return "search result";
  }

  static String getGeckoEmbeddingText(String text, TextFormatContext formatContext) {
    EmbeddingType taskType = formatContext.taskType();
    boolean isQuery = formatContext.role() != TextRole.DOCUMENT;
    String title = formatContext.title().orElse("none");
    if (title.isEmpty()) {
      title = "none";
    }
    switch (taskType) {
      case RETRIEVAL_DOCUMENT:
        return "title: " + title + " | text: " + text;
      case QUESTION_ANSWERING:
      case FACT_CHECKING:
      case CODE_RETRIEVAL:
        if (isQuery) {
          return "task: " + getTaskString(taskType) + " | query: " + text;
        } else {
          return "title: " + title + " | text: " + text;
        }
      case RETRIEVAL_QUERY:
      case SEMANTIC_SIMILARITY:
      case CLASSIFICATION:
      case CLUSTERING:
        return "task: " + getTaskString(taskType) + " | query: " + text;
    }
    return "task: " + getTaskString(taskType) + " | query: " + text;
  }

  /** Options for setting up a {@link TextEmbedder}. */
  @AutoValue
  public abstract static class TextEmbedderOptions extends TaskOptions {

    /** Builder for {@link TextEmbedderOptions}. */
    @AutoValue.Builder
    public abstract static class Builder {
      /** Sets the base options for the text embedder task. */
      public abstract Builder setBaseOptions(BaseOptions value);

      /**
       * Sets whether L2 normalization should be performed on the returned embeddings. Use this
       * option only if the model does not already contain a native <code>L2_NORMALIZATION</code> TF
       * Lite Op. In most cases, this is already the case and L2 norm is thus achieved through TF
       * Lite inference.
       *
       * <p>False by default.
       */
      public abstract Builder setL2Normalize(boolean l2Normalize);

      /**
       * Sets whether the returned embedding should be quantized to bytes via scalar quantization.
       * Embeddings are implicitly assumed to be unit-norm and therefore any dimensions is
       * guaranteed to have value in <code>[-1.0, 1.0]</code>. Use {@link #setL2Normalize(boolean)}
       * if this is not the case.
       *
       * <p>False by default.
       */
      public abstract Builder setQuantize(boolean quantize);

      /**
       * Sets the optional path to an external SentencePiece tokenizer model file (for models
       * without TFLite Model Metadata when not packaged as a {@code .task} zip bundle). Accepts
       * either a path relative to the Android app assets folder or an absolute filesystem path.
       */
      public abstract Builder setSentencePieceModelPath(String sentencePieceModelPath);

      /** Builds a {@link TextEmbedderOptions} instance. */
      public abstract TextEmbedderOptions build();
    }

    /** The {@link BaseOptions} for the text embedder task. */
    public abstract BaseOptions baseOptions();

    /**
     * Whether L2 normalization should be performed on the returned embeddings. Use this option only
     * if the model does not already contain a native <code>L2_NORMALIZATION</code> TF Lite Op. In
     * most cases, this is already the case and L2 norm is thus achieved through TF Lite inference.
     */
    public abstract boolean l2Normalize();

    /**
     * Whether the returned embedding should be quantized to bytes via scalar quantization.
     * Embeddings are implicitly assumed to be unit-norm and therefore any dimension is guaranteed
     * to have a value in {@code [-1.0, 1.0]}. Use the l2_normalize option if this is not the case.
     */
    public abstract boolean quantize();

    /**
     * Optional path to an external SentencePiece tokenizer model file (for models without TFLite
     * Model Metadata when not packaged as a {@code .task} zip bundle), as either a path relative to
     * the Android app assets folder or an absolute filesystem path.
     */
    public abstract Optional<String> sentencePieceModelPath();

    /** Instantiates a builder for {@link TextEmbedderOptions}. */
    public static Builder builder() {
      return new AutoValue_TextEmbedder_TextEmbedderOptions.Builder()
          .setL2Normalize(false)
          .setQuantize(false);
    }

    /** Converts a {@link TextEmbedderOptions} to a {@link CalculatorOptions} protobuf message. */
    @Override
    public CalculatorOptions convertToCalculatorOptionsProto() {
      BaseOptionsProto.BaseOptions.Builder baseOptionsBuilder =
          BaseOptionsProto.BaseOptions.newBuilder();
      // TODO: Temporarily use legacy TFLite until
      // TFSentencepieceTokenizeOp and RaggedTensorToTensor custom ops are
      // migrated to ABI-stable TfLiteOperator for dynamic LiteRT runtime
      // compatibility.
      baseOptionsBuilder.mergeFrom(convertBaseOptionsToProto(baseOptions(), /* useLiteRt= */ false));
      EmbedderOptionsProto.EmbedderOptions.Builder embedderOptionsBuilder =
          EmbedderOptionsProto.EmbedderOptions.newBuilder();
      embedderOptionsBuilder.setL2Normalize(l2Normalize());
      embedderOptionsBuilder.setQuantize(quantize());
      TextEmbedderGraphOptionsProto.TextEmbedderGraphOptions.Builder taskOptionsBuilder =
          TextEmbedderGraphOptionsProto.TextEmbedderGraphOptions.newBuilder()
              .setBaseOptions(baseOptionsBuilder)
              .setEmbedderOptions(embedderOptionsBuilder);
      sentencePieceModelPath()
          .filter(path -> !path.isEmpty())
          .ifPresent(path ->
              taskOptionsBuilder.setSentencePieceModel(
                  ExternalFileProto.ExternalFile.newBuilder().setFileName(path)));
      return CalculatorOptions.newBuilder()
          .setExtension(
              TextEmbedderGraphOptionsProto.TextEmbedderGraphOptions.ext,
              taskOptionsBuilder.build())
          .build();
    }
  }
}
