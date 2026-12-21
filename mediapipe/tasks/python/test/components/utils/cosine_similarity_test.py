# Copyright 2026 The MediaPipe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from mediapipe.tasks.python.components.containers import embedding_result
from mediapipe.tasks.python.components.utils import cosine_similarity

_Embedding = embedding_result.Embedding


class CosineSimilarityTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="float64_identical",
          u_values=[1.0, 0.0],
          u_dtype=np.float64,
          v_values=[1.0, 0.0],
          v_dtype=np.float64,
          expected=1.0,
      ),
      dict(
          testcase_name="float32_identical",
          u_values=[1.0, 2.0, 3.0],
          u_dtype=np.float32,
          v_values=[1.0, 2.0, 3.0],
          v_dtype=np.float32,
          expected=1.0,
      ),
      dict(
          testcase_name="float32_orthogonal",
          u_values=[1.0, 0.0],
          u_dtype=np.float32,
          v_values=[0.0, 1.0],
          v_dtype=np.float32,
          expected=0.0,
      ),
      dict(
          testcase_name="float32_and_float64",
          u_values=[1.0, 0.0],
          u_dtype=np.float32,
          v_values=[1.0, 0.0],
          v_dtype=np.float64,
          expected=1.0,
      ),
      dict(
          testcase_name="float16_identical",
          u_values=[1.0, 0.0],
          u_dtype=np.float16,
          v_values=[1.0, 0.0],
          v_dtype=np.float16,
          expected=1.0,
      ),
      dict(
          testcase_name="uint8_identical",
          u_values=[127, 0],
          u_dtype=np.uint8,
          v_values=[127, 0],
          v_dtype=np.uint8,
          expected=1.0,
      ),
  )
  def test_cosine_similarity_succeeds(
      self, u_values, u_dtype, v_values, v_dtype, expected
  ):
    u = _Embedding(embedding=np.array(u_values, dtype=u_dtype))
    v = _Embedding(embedding=np.array(v_values, dtype=v_dtype))
    self.assertAlmostEqual(
        cosine_similarity.cosine_similarity(u, v), expected, places=5
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="float64_and_uint8",
          u_dtype=np.float64,
          v_dtype=np.uint8,
      ),
      dict(
          testcase_name="float32_and_uint8",
          u_dtype=np.float32,
          v_dtype=np.uint8,
      ),
      dict(
          testcase_name="uint8_and_float32",
          u_dtype=np.uint8,
          v_dtype=np.float32,
      ),
      dict(
          testcase_name="float16_and_uint8",
          u_dtype=np.float16,
          v_dtype=np.uint8,
      ),
  )
  def test_cosine_similarity_raises_on_quantized_and_float_mix(
      self, u_dtype, v_dtype
  ):
    u = _Embedding(embedding=np.array([1, 0], dtype=u_dtype))
    v = _Embedding(embedding=np.array([1, 0], dtype=v_dtype))
    with self.assertRaisesRegex(
        ValueError,
        "Cannot compute cosine similarity between quantized and float"
        " embeddings.",
    ):
      cosine_similarity.cosine_similarity(u, v)

  @parameterized.named_parameters(
      dict(
          testcase_name="int32_and_int32",
          u_dtype=np.int32,
          v_dtype=np.int32,
      ),
      dict(
          testcase_name="int8_and_int8",
          u_dtype=np.int8,
          v_dtype=np.int8,
      ),
      dict(
          testcase_name="float32_and_int32",
          u_dtype=np.float32,
          v_dtype=np.int32,
      ),
      dict(
          testcase_name="uint8_and_int32",
          u_dtype=np.uint8,
          v_dtype=np.int32,
      ),
  )
  def test_cosine_similarity_raises_on_unsupported_dtypes(
      self, u_dtype, v_dtype
  ):
    u = _Embedding(embedding=np.array([1, 0], dtype=u_dtype))
    v = _Embedding(embedding=np.array([1, 0], dtype=v_dtype))
    with self.assertRaisesRegex(
        ValueError,
        "Cannot compute cosine similarity for unsupported embedding dtypes"
        f" \\({np.dtype(u_dtype)} and {np.dtype(v_dtype)}\\).",
    ):
      cosine_similarity.cosine_similarity(u, v)

  def test_cosine_similarity_raises_on_different_sizes(self):
    u = _Embedding(embedding=np.array([1.0, 0.0], dtype=np.float32))
    v = _Embedding(embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32))
    with self.assertRaisesRegex(
        ValueError,
        "Cannot compute cosine similarity between embeddings of different"
        " sizes",
    ):
      cosine_similarity.cosine_similarity(u, v)

  def test_cosine_similarity_raises_on_empty_embeddings(self):
    u = _Embedding(embedding=np.array([], dtype=np.float32))
    v = _Embedding(embedding=np.array([], dtype=np.float32))
    with self.assertRaisesRegex(ValueError, "empty embeddings"):
      cosine_similarity.cosine_similarity(u, v)

  def test_cosine_similarity_raises_on_zero_norm(self):
    u = _Embedding(embedding=np.array([0.0, 0.0], dtype=np.float32))
    v = _Embedding(embedding=np.array([1.0, 0.0], dtype=np.float32))
    with self.assertRaisesRegex(ValueError, "0 norm"):
      cosine_similarity.cosine_similarity(u, v)


if __name__ == "__main__":
  absltest.main()
