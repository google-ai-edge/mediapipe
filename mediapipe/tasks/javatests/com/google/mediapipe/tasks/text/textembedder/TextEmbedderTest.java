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

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import android.content.Context;
import androidx.test.core.app.ApplicationProvider;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import com.google.common.io.ByteStreams;
import com.google.mediapipe.proto.CalculatorOptionsProto.CalculatorOptions;
import com.google.mediapipe.framework.MediaPipeException;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.core.Delegate;
import com.google.mediapipe.tasks.core.EmbeddingProvider;
import com.google.mediapipe.tasks.text.textembedder.TextEmbedder.TextEmbedderOptions;
import com.google.mediapipe.tasks.text.textembedder.proto.TextEmbedderGraphOptionsProto;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import org.junit.Assume;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Test for {@link TextEmbedder}/ */
@RunWith(AndroidJUnit4.class)
public class TextEmbedderTest {
  private static final String BERT_MODEL_FILE = "mobilebert_embedding_with_metadata.tflite";
  private static final String REGEX_MODEL_FILE = "regex_one_embedding_with_metadata.tflite";
  private static final String USE_MODEL_FILE = "universal_sentence_encoder_qa_with_metadata.tflite";
  private static final String GECKO_MODEL_FILE = "gecko.task";
  private static final String EMBEDDING_GEMMA_MODEL_FILE = "embedding_gemma.task";

  private static final double DOUBLE_DIFF_TOLERANCE = 0.05;
  private static final float FLOAT_DIFF_TOLERANCE = 0.05f;

  private static File getModelFile(Context context, String filename) throws IOException {
    File sourceFile = new File("/tmp/" + filename);
    if (!sourceFile.exists()) {
      sourceFile = new File("/data/local/tmp/" + filename);
    }
    if (!sourceFile.exists()) {
      return null;
    }

    File cacheFile = new File(context.getCacheDir(), filename);
    if (!cacheFile.exists() || cacheFile.length() != sourceFile.length()) {
      try (InputStream is = new FileInputStream(sourceFile);
          OutputStream os = new FileOutputStream(cacheFile)) {
        ByteStreams.copy(is, os);
      }
    }
    return cacheFile;
  }

  @Test
  public void create_failsWithMissingModel() throws Exception {
    String nonExistentFile = "/path/to/non/existent/file";
    MediaPipeException exception =
        assertThrows(
            MediaPipeException.class,
            () ->
                TextEmbedder.createFromFile(
                    ApplicationProvider.getApplicationContext(), nonExistentFile));
    assertThat(exception).hasMessageThat().contains(nonExistentFile);
  }

  @Test
  public void create_failsWithNonCpuDelegate() throws Exception {
    for (Delegate delegate : new Delegate[] {Delegate.GPU, Delegate.NPU}) {
      TextEmbedderOptions options =
          TextEmbedderOptions.builder()
              .setBaseOptions(
                  BaseOptions.builder()
                      .setModelAssetPath(BERT_MODEL_FILE)
                      .setDelegate(delegate)
                      .build())
              .build();
      MediaPipeException exception =
          assertThrows(
              "delegate: " + delegate,
              MediaPipeException.class,
              () ->
                  TextEmbedder.createFromOptions(
                      ApplicationProvider.getApplicationContext(), options));
      assertThat(exception).hasMessageThat().contains("Only CPU delegate is supported.");
    }
  }

  @Test
  public void embed_succeedsWithBert() throws Exception {
    TextEmbedder textEmbedder =
        TextEmbedder.createFromFile(ApplicationProvider.getApplicationContext(), BERT_MODEL_FILE);

    TextEmbedderResult result0 = textEmbedder.embed("it's a charming and often affecting journey");
    assertThat(result0.embeddingResult().embeddings()).hasSize(1);
    assertThat(result0.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(512);
    assertThat(result0.embeddingResult().embeddings().get(0).floatEmbedding()[0])
        .isWithin(FLOAT_DIFF_TOLERANCE)
        .of(21.17f);
    TextEmbedderResult result1 = textEmbedder.embed("what a great and fantastic trip");
    assertThat(result1.embeddingResult().embeddings()).hasSize(1);
    assertThat(result1.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(512);
    assertThat(result1.embeddingResult().embeddings().get(0).floatEmbedding()[0])
        .isWithin(FLOAT_DIFF_TOLERANCE)
        .of(19.67f);

    // Check cosine similarity.
    double similarity =
        TextEmbedder.cosineSimilarity(
            result0.embeddingResult().embeddings().get(0),
            result1.embeddingResult().embeddings().get(0));
    assertThat(similarity).isWithin(DOUBLE_DIFF_TOLERANCE).of(0.95);
  }

  @Test
  public void embed_succeedsWithUSE() throws Exception {
    TextEmbedder textEmbedder =
        TextEmbedder.createFromFile(ApplicationProvider.getApplicationContext(), USE_MODEL_FILE);

    TextEmbedderResult result0 = textEmbedder.embed("it's a charming and often affecting journey");
    assertThat(result0.embeddingResult().embeddings()).hasSize(1);
    assertThat(result0.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(100);
    assertThat(result0.embeddingResult().embeddings().get(0).floatEmbedding()[0])
        .isWithin(FLOAT_DIFF_TOLERANCE)
        .of(1.42f);
    TextEmbedderResult result1 = textEmbedder.embed("what a great and fantastic trip");
    assertThat(result1.embeddingResult().embeddings()).hasSize(1);
    assertThat(result1.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(100);
    assertThat(result1.embeddingResult().embeddings().get(0).floatEmbedding()[0])
        .isWithin(FLOAT_DIFF_TOLERANCE)
        .of(1.40f);

    // Check cosine similarity.
    double similarity =
        TextEmbedder.cosineSimilarity(
            result0.embeddingResult().embeddings().get(0),
            result1.embeddingResult().embeddings().get(0));
    assertThat(similarity).isWithin(DOUBLE_DIFF_TOLERANCE).of(0.85);
  }

  @Test
  public void embed_succeedsWithRegex() throws Exception {
    TextEmbedder textEmbedder =
        TextEmbedder.createFromFile(ApplicationProvider.getApplicationContext(), REGEX_MODEL_FILE);

    TextEmbedderResult result0 = textEmbedder.embed("it's a charming and often affecting journey");
    assertThat(result0.embeddingResult().embeddings()).hasSize(1);
    assertThat(result0.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(16);
    assertThat(result0.embeddingResult().embeddings().get(0).floatEmbedding()[0])
        .isWithin(FLOAT_DIFF_TOLERANCE)
        .of(0.03f);
    TextEmbedderResult result1 = textEmbedder.embed("what a great and fantastic trip");
    assertThat(result1.embeddingResult().embeddings()).hasSize(1);
    assertThat(result1.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(16);
    assertThat(result1.embeddingResult().embeddings().get(0).floatEmbedding()[0])
        .isWithin(FLOAT_DIFF_TOLERANCE)
        .of(0.03f);

    // Check cosine similarity.
    double similarity =
        TextEmbedder.cosineSimilarity(
            result0.embeddingResult().embeddings().get(0),
            result1.embeddingResult().embeddings().get(0));
    assertThat(similarity).isWithin(DOUBLE_DIFF_TOLERANCE).of(1.00);
  }

  @Test
  public void classify_succeedsWithBertAndDifferentThemes() throws Exception {
    TextEmbedder textEmbedder =
        TextEmbedder.createFromFile(ApplicationProvider.getApplicationContext(), BERT_MODEL_FILE);

    TextEmbedderResult result0 =
        textEmbedder.embed(
            "When you go to this restaurant, they hold the pancake upside-down before they hand "
                + "it to you. It's a great gimmick.");
    TextEmbedderResult result1 =
        textEmbedder.embed("Let\'s make a plan to steal the declaration of independence.'");

    // Check cosine similarity.
    double similarity =
        TextEmbedder.cosineSimilarity(
            result0.embeddingResult().embeddings().get(0),
            result1.embeddingResult().embeddings().get(0));
    assertThat(similarity).isWithin(DOUBLE_DIFF_TOLERANCE).of(0.35);
  }

  @Test
  public void classify_succeedsWithUSEAndDifferentThemes() throws Exception {
    TextEmbedder textEmbedder =
        TextEmbedder.createFromFile(ApplicationProvider.getApplicationContext(), USE_MODEL_FILE);

    TextEmbedderResult result0 =
        textEmbedder.embed(
            "When you go to this restaurant, they hold the pancake upside-down before they hand "
                + "it to you. It's a great gimmick.");
    TextEmbedderResult result1 =
        textEmbedder.embed("Let\'s make a plan to steal the declaration of independence.'");

    // Check cosine similarity.
    double similarity =
        TextEmbedder.cosineSimilarity(
            result0.embeddingResult().embeddings().get(0),
            result1.embeddingResult().embeddings().get(0));
    assertThat(similarity).isWithin(DOUBLE_DIFF_TOLERANCE).of(0.78);
  }

  @Test
  public void embed_succeedsWithGecko() throws Exception {
    TextEmbedder textEmbedder =
        TextEmbedder.createFromFile(ApplicationProvider.getApplicationContext(), GECKO_MODEL_FILE);

    TextEmbedder.TextFormatContext context =
        TextEmbedder.TextFormatContext.builder()
            .setTaskType(TextEmbedder.EmbeddingType.RETRIEVAL_QUERY)
            .setRole(TextEmbedder.TextRole.QUERY)
            .build();

    TextEmbedderResult result0 =
        textEmbedder.embed("it's a charming and often affecting journey", context);
    assertThat(result0.embeddingResult().embeddings()).hasSize(1);
    assertThat(result0.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(768);
    TextEmbedderResult result1 = textEmbedder.embed("what a great and fantastic trip", context);
    assertThat(result1.embeddingResult().embeddings()).hasSize(1);
    assertThat(result1.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(768);

    // Check cosine similarity.
    double similarity =
        TextEmbedder.cosineSimilarity(
            result0.embeddingResult().embeddings().get(0),
            result1.embeddingResult().embeddings().get(0));
    assertThat(similarity).isWithin(DOUBLE_DIFF_TOLERANCE).of(0.78);
  }

  @Test
  public void options_setsSentencePieceModelPathInProto() {
    String spPath = "/tmp/sentencepiece.model";
    TextEmbedderOptions options =
        TextEmbedderOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath(GECKO_MODEL_FILE).build())
            .setSentencePieceModelPath(spPath)
            .build();
    assertThat(options.sentencePieceModelPath()).hasValue(spPath);

    CalculatorOptions calculatorOptions = options.convertToCalculatorOptionsProto();
    TextEmbedderGraphOptionsProto.TextEmbedderGraphOptions graphOptions =
        calculatorOptions.getExtension(TextEmbedderGraphOptionsProto.TextEmbedderGraphOptions.ext);
    assertThat(graphOptions.hasSentencePieceModel()).isTrue();
    assertThat(graphOptions.getSentencePieceModel().getFileName()).isEqualTo(spPath);
  }

  @Test
  public void options_omitsSentencePieceModelWhenUnsetOrEmpty() {
    TextEmbedderOptions defaultOptions =
        TextEmbedderOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath(GECKO_MODEL_FILE).build())
            .build();
    assertThat(defaultOptions.sentencePieceModelPath()).isEmpty();
    TextEmbedderGraphOptionsProto.TextEmbedderGraphOptions defaultProto =
        defaultOptions
            .convertToCalculatorOptionsProto()
            .getExtension(TextEmbedderGraphOptionsProto.TextEmbedderGraphOptions.ext);
    assertThat(defaultProto.hasSentencePieceModel()).isFalse();

    TextEmbedderOptions emptyPathOptions =
        TextEmbedderOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath(GECKO_MODEL_FILE).build())
            .setSentencePieceModelPath("")
            .build();
    TextEmbedderGraphOptionsProto.TextEmbedderGraphOptions emptyPathProto =
        emptyPathOptions
            .convertToCalculatorOptionsProto()
            .getExtension(TextEmbedderGraphOptionsProto.TextEmbedderGraphOptions.ext);
    assertThat(emptyPathProto.hasSentencePieceModel()).isFalse();
  }

  @Test
  public void create_failsWithSentencePieceModelPathAndLiteRtLmModel() throws Exception {
    Context context = ApplicationProvider.getApplicationContext();
    File fakeLiteRtLmFile = File.createTempFile("fake_model_", ".litertlm", context.getCacheDir());
    try {
      try (FileOutputStream os = new FileOutputStream(fakeLiteRtLmFile)) {
        os.write("LITERTLMdummy".getBytes(StandardCharsets.UTF_8));
      }
      TextEmbedderOptions options =
          TextEmbedderOptions.builder()
              .setBaseOptions(
                  BaseOptions.builder()
                      .setModelAssetPath(fakeLiteRtLmFile.getAbsolutePath())
                      .build())
              .setSentencePieceModelPath("/tmp/sentencepiece.model")
              .build();
      MediaPipeException exception =
          assertThrows(
              MediaPipeException.class, () -> TextEmbedder.createFromOptions(context, options));
      assertThat(exception)
          .hasMessageThat()
          .contains("sentencePieceModelPath is not supported for LiteRT-LM models.");
    } finally {
      fakeLiteRtLmFile.delete();
    }
  }

  @Test
  public void embed_succeedsWithEmbeddingGemma() throws Exception {
    TextEmbedder textEmbedder =
        TextEmbedder.createFromFile(
            ApplicationProvider.getApplicationContext(), EMBEDDING_GEMMA_MODEL_FILE);

    TextEmbedder.TextFormatContext context =
        TextEmbedder.TextFormatContext.builder()
            .setTaskType(TextEmbedder.EmbeddingType.RETRIEVAL_QUERY)
            .setRole(TextEmbedder.TextRole.QUERY)
            .build();

    TextEmbedderResult result0 =
        textEmbedder.embed("it's a charming and often affecting journey", context);
    assertThat(result0.embeddingResult().embeddings()).hasSize(1);
    assertThat(result0.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(768);
    TextEmbedderResult result1 = textEmbedder.embed("what a great and fantastic trip", context);
    assertThat(result1.embeddingResult().embeddings()).hasSize(1);
    assertThat(result1.embeddingResult().embeddings().get(0).floatEmbedding()).hasLength(768);
    // Check cosine similarity.
    double similarity =
        TextEmbedder.cosineSimilarity(
            result0.embeddingResult().embeddings().get(0),
            result1.embeddingResult().embeddings().get(0));
    assertThat(similarity).isWithin(DOUBLE_DIFF_TOLERANCE).of(0.52);
  }

  @Test
  public void getProvider_embedsContentSuccessfully() throws Exception {
    try (TextEmbedder textEmbedder =
        TextEmbedder.createFromFile(
            ApplicationProvider.getApplicationContext(), REGEX_MODEL_FILE)) {
      EmbeddingProvider provider = textEmbedder.getProvider();
      assertThat(provider).isNotNull();

      List<Object> content = new ArrayList<>();
      content.add("it's a charming and often affecting journey");

      float[] embedding = provider.embedContent(content);
      assertThat(embedding).isNotNull();
      assertThat(embedding).hasLength(16);
      assertThat(embedding[0]).isWithin(FLOAT_DIFF_TOLERANCE).of(0.03f);
    }
  }
}
