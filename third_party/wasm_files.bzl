"""
WASM dependencies for MediaPipe.

This file is auto-generated.
"""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_file")

# buildifier: disable=unnamed-macro
def wasm_files():
    """WASM dependencies for MediaPipe."""

    http_file(
        name = "com_google_mediapipe_tasks_web_vision_wasm_vision_wasm_module_internal_wasm",
        sha256 = "1142149f3d54523e31ead2c93b69c3d8b2e53fc164e23f116d47c3dce069f091",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/vision/wasm/vision_wasm_module_internal.wasm?generation=1797611729918469"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_vision_wasm_vision_wasm_module_internal_js",
        sha256 = "63123c02c76b76e1149a41e4188ed5977a02010ecb85def153de853e6a609cd0",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/vision/wasm/vision_wasm_module_internal.js?generation=1797611730576287"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_vision_wasm_vision_wasm_internal_wasm",
        sha256 = "5cace77055eff2c3a360792416e7bee38f5bf29489c2792019be8d051727c72f",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/vision/wasm/vision_wasm_internal.wasm?generation=1797611731541255"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_vision_wasm_vision_wasm_internal_js",
        sha256 = "8d6b8126c41ac7afc332c8539b013f40d03e6fe3c324ccb27783524689053477",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/vision/wasm/vision_wasm_internal.js?generation=1797611732178572"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_text_wasm_text_wasm_module_internal_wasm",
        sha256 = "b08e8d93c1d82c5025194201a1fdcf1dc1b60b2fb147b77e3133f2ee193b5304",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/text/wasm/text_wasm_module_internal.wasm?generation=1797611733126951"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_text_wasm_text_wasm_module_internal_js",
        sha256 = "6cc06166780df5b0bce31ac3d2a796101854bccd62842de442f86193e1ff00cb",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/text/wasm/text_wasm_module_internal.js?generation=1797611733753852"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_text_wasm_text_wasm_internal_wasm",
        sha256 = "886f12925f54ac9c985e6a0ef3b24d098f711820407fb2735d8cb3def8bb2618",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/text/wasm/text_wasm_internal.wasm?generation=1797611734609989"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_text_wasm_text_wasm_internal_js",
        sha256 = "6e9c09a65e65c9a7d2aeec4c3dbf9d59a51d5b94125c7fca0b602d31af46bfcc",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/text/wasm/text_wasm_internal.js?generation=1797611735234786"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_retrieval_wasm_retrieval_wasm_module_internal_wasm",
        sha256 = "12badbff972bb17b22a5350faf63c7e0fe782ee40e53cf965a902899442ef512",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/retrieval/wasm/retrieval_wasm_module_internal.wasm?generation=1797611736469590"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_retrieval_wasm_retrieval_wasm_module_internal_js",
        sha256 = "4087994589a4f2fa8f2cefeab732f17984b0a2779231a6ee5c9b56cfa0b90a16",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/retrieval/wasm/retrieval_wasm_module_internal.js?generation=1797611737076788"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_retrieval_wasm_retrieval_wasm_internal_wasm",
        sha256 = "ef245ff3af01488678ac941a6d7b1338e2dd51d029071654a20a984cac64e482",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/retrieval/wasm/retrieval_wasm_internal.wasm?generation=1797611738753564"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_retrieval_wasm_retrieval_wasm_internal_js",
        sha256 = "398e94ad31df4478acd43674a663d8d2067726b1683b84775c6481245e284c21",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/retrieval/wasm/retrieval_wasm_internal.js?generation=1797611739368181"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_genai_wasm_genai_wasm_module_internal_wasm",
        sha256 = "c4ffaa09bbf82c7e05622297df92e65b0e0f2b82d473b0ed5ec593bf71cbcf71",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/genai/wasm/genai_wasm_module_internal.wasm?generation=1797005168877003"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_genai_wasm_genai_wasm_module_internal_js",
        sha256 = "8bc1500fa3b1c38ae19fc397cfbac21c32da0719f2cbf52e4623f2183d7233ab",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/genai/wasm/genai_wasm_module_internal.js?generation=1797005170109665"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_genai_wasm_genai_wasm_internal_wasm",
        sha256 = "7bf57089e3827bfc54be18e94c2173a50edd57a39e24cd22736ab05fd39ac248",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/genai/wasm/genai_wasm_internal.wasm?generation=1797005172931792"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_genai_wasm_genai_wasm_internal_js",
        sha256 = "c3f4a6940efeaf9ee8d8f3aae4ba3d23be68e4d876b4c95c5076828cf714d933",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/genai/wasm/genai_wasm_internal.js?generation=1797005174158681"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_decision_wasm_decision_wasm_module_internal_wasm",
        sha256 = "24e18e2f15cf119b7c596cf598fd48425b35ab5015ac5a8d7f7872aa4fe922fb",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/decision/wasm/decision_wasm_module_internal.wasm?generation=1797611741076243"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_decision_wasm_decision_wasm_module_internal_js",
        sha256 = "3234570ccc98dd0ec1f9481de8e2184816e1262679deee3d1c04d8323560085d",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/decision/wasm/decision_wasm_module_internal.js?generation=1797611741716236"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_decision_wasm_decision_wasm_internal_wasm",
        sha256 = "eed1657ae4c1e3d2dc14d56fed752174d94b731af950a066ad233770937011ff",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/decision/wasm/decision_wasm_internal.wasm?generation=1797611743521522"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_decision_wasm_decision_wasm_internal_js",
        sha256 = "a5a2c83503347ec8d2bba99108d0f4bac5df750cd7da928ee49106ef6263957f",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/decision/wasm/decision_wasm_internal.js?generation=1797611744156830"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_audio_wasm_audio_wasm_module_internal_wasm",
        sha256 = "3353638472d09e3c593dd3e6b2b0fcdc1d85874b3086efb3cd072125c168f51f",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/audio/wasm/audio_wasm_module_internal.wasm?generation=1797611745465158"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_audio_wasm_audio_wasm_module_internal_js",
        sha256 = "7361d45ffde8d94bbdac0f29b2a4acd881651a2a798603e94503de17b042f944",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/audio/wasm/audio_wasm_module_internal.js?generation=1797611746096212"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_audio_wasm_audio_wasm_internal_wasm",
        sha256 = "c673cb1fc6d844a3b3b2bde85dbadeb7b8f9e64e5d7eb58320ac7e307157fe5a",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/audio/wasm/audio_wasm_internal.wasm?generation=1797611747918493"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_audio_wasm_audio_wasm_internal_js",
        sha256 = "58be778c7c330e42a35938c5b224aeffe71c41b3a70fb88747cc5c774a225d9b",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/audio/wasm/audio_wasm_internal.js?generation=1797611748545853"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_vision_wasm_mask_tracker_wasm_internal_wasm",
        sha256 = "353fefcc5ab3133033ad2487e4405210950eabcf5bf1ad72aa153e829a84554a",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/vision/wasm/mask_tracker_wasm_internal.wasm?generation=1797611749996995"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_vision_wasm_mask_tracker_wasm_internal_js",
        sha256 = "78ab8602ba7b64a31c83f8db7e8d68f998072fd8f2b45a6ef1876d78f4d6ab75",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/vision/wasm/mask_tracker_wasm_internal.js?generation=1797611750722083"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_vision_wasm_mask_tracker_wasm_module_internal_wasm",
        sha256 = "c1709b108b98fd62f58195be4378d71c22d4b9424f311c61747d37d8945cb89b",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/vision/wasm/mask_tracker_wasm_module_internal.wasm?generation=1797611751885877"],
    )

    http_file(
        name = "com_google_mediapipe_tasks_web_vision_wasm_mask_tracker_wasm_module_internal_js",
        sha256 = "c9f2662471c2f727be3397da55e46d5f7efe84da1d5883be61b2fbd5dd314c71",
        urls = ["https://storage.googleapis.com/mediapipe-assets/wasm/tasks/web/vision/wasm/mask_tracker_wasm_module_internal.js?generation=1797611752454721"],
    )
