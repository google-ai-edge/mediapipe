# The retrieval library is self-contained: the universal embedder consumes
# images directly, so the corresponding vision `MpImage*` C API is compiled into
# (and exported from) this library as well. Handles must not be shared with the
# vision library.
VERS_1.0 {
  global:
    MpErrorFree;
    MpFlatbuffer*;
    MpImage*;
    MpRemoveLoggingCallback;
    MpSemanticRetriever*;
    MpSetLoggingCallback;
    MpStringList*;
    MpUniversalEmbedder*;
  local:
    *;
};
