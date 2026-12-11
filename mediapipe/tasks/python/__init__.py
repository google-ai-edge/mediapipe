# Copyright 2022 The MediaPipe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MediaPipe Tasks API.

Access symbols as attributes on `mediapipe` (`import mediapipe as mp;
mp.tasks.vision.ImageProcessingOptions`), or import submodules directly from
`mediapipe.tasks.python` (`from mediapipe.tasks.python import vision`).
"""

from . import audio
from . import components
from . import core
from . import decision
from . import retrieval
from . import text
from . import vision

BaseOptions = core.base_options.BaseOptions

# Remove unnecessary modules to avoid duplication in API docs.
del core
