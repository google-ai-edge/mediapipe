/* Copyright 2026 The MediaPipe Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

package com.google.mediapipe.tasks.retrieval.universalembedder;

import static java.nio.charset.StandardCharsets.US_ASCII;
import static java.nio.charset.StandardCharsets.UTF_8;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.ColorSpace;
import android.graphics.ImageDecoder;
import androidx.annotation.VisibleForTesting;
import com.google.ai.edge.litertlm.Backend;
import com.google.ai.edge.litertlm.EmbeddingEngine;
import com.google.ai.edge.litertlm.EmbeddingEngineConfig;
import com.google.ai.edge.litertlm.EmbeddingOptions;
import com.google.ai.edge.litertlm.EmbeddingResponse;
import com.google.ai.edge.litertlm.InputData;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.mediapipe.calculator.proto.InferenceCalculatorProto.InferenceCalculatorOptions.Delegate.LiteRt;
import com.google.mediapipe.framework.MediaPipeException;
import com.google.mediapipe.framework.image.BitmapExtractor;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.components.containers.AudioData;
import com.google.mediapipe.tasks.components.containers.Embedding;
import com.google.mediapipe.tasks.components.containers.EmbeddingResult;
import com.google.mediapipe.tasks.components.utils.CosineSimilarity;
import com.google.mediapipe.tasks.core.AudioPart;
import com.google.mediapipe.tasks.core.BaseOptionsUtils;
import com.google.mediapipe.tasks.core.Delegate;
import com.google.mediapipe.tasks.core.EmbeddingProvider;
import com.google.mediapipe.tasks.core.ImagePart;
import com.google.mediapipe.tasks.core.TextPart;
import com.google.mediapipe.tasks.core.logging.TasksStatsLogger;
import com.google.mediapipe.tasks.core.logging.TasksStatsLoggerFactory;
import com.google.mediapipe.tasks.core.proto.BaseOptionsProto;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicLong;

/**
 * UniversalEmbedder combines the features of the existing Audio, Text, and Image embedders, while
 * adding support for video embeddings. It wraps the native LiteRT-LM EmbeddingEngine directly,
 * providing real on-device multimodal embeddings.
 */
@SuppressWarnings({"IfChainToSwitch", "PatternMatchingInstanceof"})
public final class UniversalEmbedder implements AutoCloseable {

  private static final int TGA_HEADER_SIZE = 18;
  private static final int MAX_TGA_DIMENSION = 0xFFFF;
  private static final long MAX_NORMALIZED_IMAGE_PIXELS = 16L * 1024L * 1024L;
  private static final int MAX_FTYP_SCAN_BYTES = 256;
  private static final int MAX_JPEG_MARKERS_TO_SCAN = 1024;
  private static final ImmutableSet<String> HEIF_BRANDS =
      ImmutableSet.of(
          "heic", "heix", "hevc", "hevx", "heim", "heis", "hevm", "hevs", "mif1", "msf1", "miaf",
          "avif", "avis");

  private final UniversalEmbedderOptions options;
  private final EmbeddingEngine engine;
  private final TasksStatsLogger statsLogger;
  private final AtomicLong syntheticTimestamp = new AtomicLong(0);

  private UniversalEmbedder(Context context, UniversalEmbedderOptions options) {
    this.options = options;
    this.statsLogger =
        TasksStatsLoggerFactory.create(context, "UniversalEmbedder", /* taskRunningModeStr= */ "");
    this.statsLogger.logSessionStart();

    BaseOptionsProto.BaseOptions proto =
        BaseOptionsUtils.convertBaseOptionsToProto(options.baseOptions());

    String finalPath = null;
    Integer fd = null;
    if (proto.getModelAsset().hasFileDescriptorMeta()
        && proto.getModelAsset().getFileDescriptorMeta().getFd() > 0) {
      fd = proto.getModelAsset().getFileDescriptorMeta().getFd();
    } else if (!proto.getModelAsset().getFileName().isEmpty()) {
      finalPath = proto.getModelAsset().getFileName();
    } else {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.INVALID_ARGUMENT,
          "Model path or file descriptor must be specified in BaseOptions.");
    }

    Backend defaultBackend = getBackend(context, proto);
    Backend backend =
        options.textDelegate().isPresent()
            ? getBackendForDelegate(context, options.textDelegate().get(), defaultBackend)
            : defaultBackend;
    Backend visionBackend =
        options.visionDelegate().isPresent()
            ? getBackendForDelegate(context, options.visionDelegate().get(), defaultBackend)
            : defaultBackend;
    Backend audioBackend =
        options.audioDelegate().isPresent()
            ? getBackendForDelegate(context, options.audioDelegate().get(), defaultBackend)
            : defaultBackend;

    Integer maxInputLength = options.maxInputLength().orElse(null);
    Integer visionTokensPerImage = options.visionTokensPerImage().orElse(null);

    String cacheDir = options.cacheDir().orElseGet(() -> context.getCacheDir().getAbsolutePath());

    EmbeddingEngineConfig config =
        new EmbeddingEngineConfig(
            finalPath,
            backend,
            visionBackend,
            audioBackend,
            cacheDir,
            fd,
            maxInputLength,
            visionTokensPerImage,
            options
                .activationDataType()
                .map(UniversalEmbedderOptions.ActivationDataType::toLiteRtLmType)
                .orElse(null));
    this.engine = new EmbeddingEngine(config);
    this.engine.initialize();
  }

  private static Backend getBackendForDelegate(
      Context context, Delegate delegate, Backend mainBackend) {
    switch (delegate) {
      case GPU:
        return new Backend.GPU();
      case NPU:
        String dispatchDir =
            mainBackend instanceof Backend.NPU
                ? ((Backend.NPU) mainBackend).getNativeLibraryDir()
                : (context.getApplicationInfo() != null
                        && context.getApplicationInfo().nativeLibraryDir != null
                    ? context.getApplicationInfo().nativeLibraryDir
                    : "");
        return new Backend.NPU(dispatchDir);
      case CPU:
      default:
        return new Backend.CPU();
    }
  }

  /**
   * Evaluates the selected acceleration configurations inside {@link BaseOptions} and maps them to
   * a native LiteRT-LM {@link Backend} with robust validation.
   */
  private static Backend getBackend(Context context, BaseOptionsProto.BaseOptions proto) {
    if (proto == null) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.INVALID_ARGUMENT, "BaseOptions proto cannot be null.");
    }

    try {
      if (proto.getAcceleration().hasGpu()) {
        return new Backend.GPU();
      }

      if (proto.getAcceleration().hasLitert()) {
        LiteRt litert = proto.getAcceleration().getLitert();

        if (litert.hasNpu()) {
          String dispatchDir =
              context.getApplicationInfo() != null
                      && context.getApplicationInfo().nativeLibraryDir != null
                  ? context.getApplicationInfo().nativeLibraryDir
                  : "";
          String customPath = litert.getNpu().getDispatchLibraryPath();
          if (!customPath.isEmpty()) {
            File customDir = new File(customPath);
            if (!customDir.exists()) {
              throw new MediaPipeException(
                  MediaPipeException.StatusCode.INVALID_ARGUMENT,
                  "NPU dispatch library directory does not exist: " + customPath);
            }
            dispatchDir = customPath;
          }
          return new Backend.NPU(dispatchDir);
        }

        if (litert.hasGpu()) {
          return new Backend.GPU();
        }

        if (litert.hasCpu()) {
          return new Backend.CPU();
        }

        return new Backend.CPU();
      }

      return new Backend.CPU();
    } catch (MediaPipeException e) {
      throw e;
    } catch (RuntimeException e) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.INTERNAL,
          "Failed to configure backend execution engine: " + e.getMessage(),
          e);
    }
  }

  public static UniversalEmbedder createFromOptions(
      Context context, UniversalEmbedderOptions options) {
    return new UniversalEmbedder(context, options);
  }

  public EmbeddingResult embedText(String text) {
    ImmutableList<InputData> contents = ImmutableList.of(new InputData.Text(text));
    return executeInference(contents);
  }

  public EmbeddingResult embedImage(MPImage image) {
    Bitmap bitmap = BitmapExtractor.extract(image);
    ImmutableList<InputData> contents = ImmutableList.of(new InputData.Image(encodeAsTga(bitmap)));
    return executeInference(contents);
  }

  public EmbeddingResult embedAudio(AudioData audioData) {
    byte[] wavBytes = encodeAudioDataAsWav(audioData);
    ImmutableList<InputData> contents = ImmutableList.of(new InputData.Audio(wavBytes));
    return executeInference(contents);
  }

  /**
   * Performs embedding extraction on multi-modal parts of a content block.
   *
   * @param content the list of multi-modal content to embed.
   * @return a {@link EmbeddingResult} object that contains the embeddings.
   */
  public EmbeddingResult embedContent(List<Object> content) {
    return executeInference(convertToInputData(content));
  }

  public EmbeddingProvider getProvider() {
    return new EmbeddingProvider() {
      @Override
      public float[] embedContent(List<Object> content) {
        EmbeddingResult result = UniversalEmbedder.this.embedContent(content);
        if (result.embeddings().isEmpty()) {
          return new float[0];
        }
        return result.embeddings().get(0).floatEmbedding();
      }
    };
  }

  private List<InputData> convertToInputData(List<Object> content) {
    List<InputData> contents = new ArrayList<>();
    for (Object obj : content) {
      if (obj instanceof InputData) {
        contents.add((InputData) obj);
      } else if (obj instanceof TextPart) {
        contents.add(new InputData.Text(((TextPart) obj).getText()));
      } else if (obj instanceof ImagePart) {
        ImagePart imagePart = (ImagePart) obj;
        byte[] imageBytes = imagePart.imageBytes();
        if (imageBytes == null) {
          throw new IllegalArgumentException(
              "ImagePart passed to UniversalEmbedder must have in-memory imageBytes.");
        }
        contents.add(new InputData.Image(normalizeImageBytes(imageBytes)));
      } else if (obj instanceof AudioPart) {
        AudioPart audioPart = (AudioPart) obj;
        if (audioPart.audioData() != null) {
          contents.add(new InputData.Audio(encodeAudioDataAsWav(audioPart.audioData())));
        } else {
          throw new IllegalArgumentException(
              "AudioPart passed to UniversalEmbedder must have in-memory audioData.");
        }
      } else if (obj instanceof String) {
        contents.add(new InputData.Text((String) obj));
      } else if (obj instanceof byte[]) {
        byte[] bytes = (byte[]) obj;
        if (AudioPart.isWavHeader(bytes)) {
          contents.add(new InputData.Audio(bytes));
        } else {
          contents.add(new InputData.Image(normalizeImageBytes(bytes)));
        }
      } else if (obj instanceof MPImage) {
        Bitmap bitmap = BitmapExtractor.extract((MPImage) obj);
        contents.add(new InputData.Image(encodeAsTga(bitmap)));
      } else if (obj instanceof AudioData) {
        contents.add(new InputData.Audio(encodeAudioDataAsWav((AudioData) obj)));
      } else {
        contents.add(new InputData.Text(String.valueOf(obj)));
      }
    }
    return contents;
  }

  private static byte[] encodeAudioDataAsWav(AudioData audioData) {
    float[] buffer = audioData.getBuffer();
    AudioData.AudioDataFormat format = audioData.getFormat();
    return encodeAsWav(buffer, (int) format.getSampleRate(), format.getNumOfChannels());
  }

  private EmbeddingResult executeInference(List<InputData> contents) {
    long timestamp = syntheticTimestamp.getAndIncrement();
    statsLogger.recordCpuInputArrival(timestamp);
    EmbeddingOptions embeddingOptions = new EmbeddingOptions(options.l2Normalize());
    EmbeddingResponse response = engine.computeEmbedding(contents, embeddingOptions);
    Embedding embedding =
        Embedding.create(response.getEmbedding(), new byte[0], 0, Optional.empty());
    statsLogger.recordInvocationEnd(timestamp);
    return EmbeddingResult.create(Collections.singletonList(embedding), Optional.empty());
  }

  /** Utility function to compute cosine similarity between two {@link Embedding} objects. */
  public static double cosineSimilarity(Embedding u, Embedding v) {
    return CosineSimilarity.compute(u, v);
  }

  /** Utility function to compute cosine similarity between two float arrays. */
  public static double cosineSimilarity(float[] vectorA, float[] vectorB) {
    Embedding embeddingA = Embedding.create(vectorA, new byte[0], 0, Optional.empty());
    Embedding embeddingB = Embedding.create(vectorB, new byte[0], 0, Optional.empty());
    return CosineSimilarity.compute(embeddingA, embeddingB);
  }

  private static byte[] encodeAsWav(float[] pcmData, int sampleRate, int channels) {
    int dataSize = pcmData.length * 2;
    ByteBuffer buffer = ByteBuffer.allocate(44 + dataSize).order(ByteOrder.LITTLE_ENDIAN);

    // 1. RIFF Header
    buffer.put("RIFF".getBytes());
    buffer.putInt(dataSize + 36);
    buffer.put("WAVEfmt ".getBytes(UTF_8));

    // 2. Format Chunk
    buffer.putInt(16); // Subchunk1Size (16 for PCM)
    buffer.putShort((short) 1); // AudioFormat (1 for PCM)
    buffer.putShort((short) channels); // NumChannels
    buffer.putInt(sampleRate); // SampleRate
    buffer.putInt(sampleRate * channels * 2); // ByteRate
    buffer.putShort((short) (channels * 2)); // BlockAlign
    buffer.putShort((short) 16); // BitsPerSample

    // 3. Data Chunk
    buffer.put("data".getBytes());
    buffer.putInt(dataSize);

    // 4. Convert and write PCM Audio Data
    for (float sample : pcmData) {
      short val = (short) Math.max(-32768, Math.min(32767, Math.round(sample * 32767.0f)));
      buffer.putShort(val);
    }

    return buffer.array();
  }

  @VisibleForTesting
  static byte[] normalizeImageBytes(byte[] imageBytes) {
    if (imageBytes.length == 0 || !needsAndroidBitmapNormalization(imageBytes)) {
      return imageBytes;
    }
    Bitmap bitmap;
    try {
      ImageDecoder.Source source = ImageDecoder.createSource(ByteBuffer.wrap(imageBytes));
      bitmap = ImageDecoder.decodeBitmap(source, UniversalEmbedder::configureImageDecoder);
    } catch (MediaPipeException e) {
      throw e;
    } catch (IOException | RuntimeException e) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.INVALID_ARGUMENT,
          "Failed to decode image bytes for normalization: " + e.getMessage(),
          e);
    }
    try {
      return encodeAsTga(bitmap);
    } finally {
      bitmap.recycle();
    }
  }

  private static void configureImageDecoder(
      ImageDecoder decoder, ImageDecoder.ImageInfo info, ImageDecoder.Source src) {
    validateNormalizedDimensions(info.getSize().getWidth(), info.getSize().getHeight());
    decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
    decoder.setUnpremultipliedRequired(true);
    decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
  }

  private static boolean needsAndroidBitmapNormalization(byte[] imageBytes) {
    return isWebp(imageBytes)
        || isHeifOrAvif(imageBytes)
        || isTiff(imageBytes)
        || isBmp(imageBytes)
        || isCmykJpeg(imageBytes);
  }

  private static boolean isWebp(byte[] imageBytes) {
    // WebP: "RIFF".... "WEBP"
    return imageBytes.length >= 12
        && imageBytes[0] == 'R'
        && imageBytes[1] == 'I'
        && imageBytes[2] == 'F'
        && imageBytes[3] == 'F'
        && imageBytes[8] == 'W'
        && imageBytes[9] == 'E'
        && imageBytes[10] == 'B'
        && imageBytes[11] == 'P';
  }

  private static boolean isHeifOrAvif(byte[] imageBytes) {
    // HEIC/HEIF/AVIF: ISO BMFF "ftyp" box with supported image major or compatible brand.
    if (imageBytes.length < 12
        || imageBytes[4] != 'f'
        || imageBytes[5] != 't'
        || imageBytes[6] != 'y'
        || imageBytes[7] != 'p') {
      return false;
    }
    long boxSize =
        ((long) (imageBytes[0] & 0xFF) << 24)
            | ((long) (imageBytes[1] & 0xFF) << 16)
            | ((long) (imageBytes[2] & 0xFF) << 8)
            | (imageBytes[3] & 0xFF);
    if (boxSize < 12) {
      return false;
    }
    String majorBrand = new String(imageBytes, 8, 4, US_ASCII);
    if (HEIF_BRANDS.contains(majorBrand)) {
      return true;
    }
    int scanLimit = (int) Math.min(boxSize, Math.min(imageBytes.length, MAX_FTYP_SCAN_BYTES));
    for (int offset = 16; offset + 4 <= scanLimit; offset += 4) {
      String compatibleBrand = new String(imageBytes, offset, 4, US_ASCII);
      if (HEIF_BRANDS.contains(compatibleBrand)) {
        return true;
      }
    }
    return false;
  }

  private static boolean isTiff(byte[] imageBytes) {
    // TIFF: little-endian ("II*\0") or big-endian ("MM\0*").
    return imageBytes.length >= 4
        && ((imageBytes[0] == 'I'
                && imageBytes[1] == 'I'
                && imageBytes[2] == 0x2A
                && imageBytes[3] == 0x00)
            || (imageBytes[0] == 'M'
                && imageBytes[1] == 'M'
                && imageBytes[2] == 0x00
                && imageBytes[3] == 0x2A));
  }

  private static boolean isBmp(byte[] imageBytes) {
    // BMP: "BM" header (stb_image does not support all BMP compression variants).
    return imageBytes.length >= 14 && imageBytes[0] == 'B' && imageBytes[1] == 'M';
  }

  private static boolean isCmykJpeg(byte[] imageBytes) {
    // JPEG SOI (0xFF 0xD8): walk marker segments up to SOS/EOI and check whether the SOF*
    // frame header declares 4 components (CMYK/YCCK), which stb_image does not convert to sRGB.
    int len = imageBytes.length;
    if (len < 4 || (imageBytes[0] & 0xFF) != 0xFF || (imageBytes[1] & 0xFF) != 0xD8) {
      return false;
    }
    int pos = 2;
    int markersScanned = 0;
    while (pos < len && markersScanned < MAX_JPEG_MARKERS_TO_SCAN) {
      if ((imageBytes[pos] & 0xFF) != 0xFF) {
        return false;
      }
      while (pos < len && (imageBytes[pos] & 0xFF) == 0xFF) {
        pos++;
      }
      if (pos >= len) {
        return false;
      }
      int marker = imageBytes[pos++] & 0xFF;
      markersScanned++;
      // Stop at Start of Scan (0xDA) or End of Image (0xD9).
      if (marker == 0xDA || marker == 0xD9) {
        return false;
      }
      // Standalone markers without a length field (TEM, RST0..RST7, SOI).
      if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) {
        continue;
      }
      if (marker == 0x00 || len - pos < 2) {
        return false;
      }
      int segLen = ((imageBytes[pos] & 0xFF) << 8) | (imageBytes[pos + 1] & 0xFF);
      if (segLen < 2 || segLen - 2 > len - (pos + 2)) {
        return false;
      }
      // SOF0..SOF15 markers (excluding DHT 0xC4, JPG 0xC8, DAC 0xCC):
      // after the 2-byte length, layout is precision(1), height(2), width(2), numComponents(1).
      if (marker >= 0xC0
          && marker <= 0xCF
          && marker != 0xC4
          && marker != 0xC8
          && marker != 0xCC) {
        if (segLen < 8) {
          return false;
        }
        int numComponents = imageBytes[pos + 7] & 0xFF;
        return numComponents == 4;
      }
      pos += segLen;
    }
    return false;
  }

  private static void validateNormalizedDimensions(int width, int height) {
    if (width <= 0
        || height <= 0
        || width > MAX_TGA_DIMENSION
        || height > MAX_TGA_DIMENSION
        || (long) width * height > MAX_NORMALIZED_IMAGE_PIXELS) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.INVALID_ARGUMENT,
          "Image dimensions " + width + "x" + height + " could not be normalized to TGA.");
    }
  }

  private static byte[] encodeAsTga(Bitmap bitmap) {
    int width = bitmap.getWidth();
    int height = bitmap.getHeight();
    validateNormalizedDimensions(width, height);

    byte[] tgaBytes = new byte[TGA_HEADER_SIZE + width * height * 3];
    // 18-byte uncompressed top-down 24-bit BGR TGA header (matching Swift).
    tgaBytes[2] = 2; // Uncompressed True-color
    tgaBytes[12] = (byte) (width & 0xFF);
    tgaBytes[13] = (byte) ((width >> 8) & 0xFF);
    tgaBytes[14] = (byte) (height & 0xFF);
    tgaBytes[15] = (byte) ((height >> 8) & 0xFF);
    tgaBytes[16] = 24; // 24 bits per pixel
    tgaBytes[17] = 0x20; // Top-down origin, 0 alpha bits

    int[] rowPixels = new int[width];
    int dst = TGA_HEADER_SIZE;
    for (int y = 0; y < height; y++) {
      bitmap.getPixels(rowPixels, 0, width, 0, y, width, 1);
      for (int x = 0; x < width; x++) {
        int argb = rowPixels[x];
        tgaBytes[dst++] = (byte) (argb & 0xFF); // B
        tgaBytes[dst++] = (byte) ((argb >> 8) & 0xFF); // G
        tgaBytes[dst++] = (byte) ((argb >> 16) & 0xFF); // R
      }
    }
    return tgaBytes;
  }

  @Override
  public void close() {
    statsLogger.logSessionEnd();
    engine.close();
  }
}
