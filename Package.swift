// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "MediaPipeTasks",
    platforms: [
        .iOS(.v15),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "MediaPipeTasksCommon",
            targets: [
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksLinker",
            ]
        ),
        .library(
            name: "MediaPipeTasksVision",
            targets: [
                "MediaPipeTasksVision",
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksRuntime",
                "MediaPipeTasksGpuRuntime",
                "MediaPipeTasksGraphRuntime",
                "MediaPipeTasksLinker",
            ]
        ),
        .library(
            name: "MediaPipeTasksText",
            targets: [
                "MediaPipeTasksText",
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksRuntime",
                "MediaPipeTasksGpuRuntime",
                "MediaPipeTasksGraphRuntime",
                "MediaPipeTasksLmRuntime",
                "MediaPipeTasksLinker",
            ]
        ),
        .library(
            name: "MediaPipeTasksAudio",
            targets: [
                "MediaPipeTasksAudio",
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksRuntime",
                "MediaPipeTasksGpuRuntime",
                "MediaPipeTasksGraphRuntime",
                "MediaPipeTasksLmRuntime",
                "MediaPipeTasksLinker",
            ]
        ),
        .library(
            name: "MediaPipeTasksRetrieval",
            targets: [
                "MediaPipeTasksRetrieval",
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksRuntime",
                "MediaPipeTasksGpuRuntime",
                "MediaPipeTasksLinker",
            ]
        ),
        .library(
            name: "MediaPipeTasksDecision",
            targets: [
                "MediaPipeTasksDecision",
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksRuntime",
                "MediaPipeTasksGpuRuntime",
                "MediaPipeTasksLinker",
            ]
        ),
    ],
    dependencies: [],
    targets: [
        .binaryTarget(
            name: "MediaPipeTasksCommonBinary",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksCommon-1.5.0.xcframework.zip",
            checksum: "e278678352d660429ffac8b5dd9d3bccb0cbef85cf14b279975a369f8bd264e5"
        ),
        .binaryTarget(
            name: "MediaPipeTasksRuntime",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksRuntime-1.5.0.xcframework.zip",
            checksum: "760ee9162e2952036d58a47f4b0eef55d43024f5641658994ad3af8f3ce10ddf"
        ),
        .binaryTarget(
            name: "MediaPipeTasksGpuRuntime",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksGpuRuntime-1.5.0.xcframework.zip",
            checksum: "4e6adb73d4906aca5d6a6ddb711699d594b4502f5bcffb260138294f9d68386e"
        ),
        .binaryTarget(
            name: "MediaPipeTasksGraphRuntime",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksGraphRuntime-1.5.0.xcframework.zip",
            checksum: "3c33dd9ae200e61ec8d0a93e91ecf46fabc9fe5361e0b32b9f177d3fae15fb06"
        ),
        .binaryTarget(
            name: "MediaPipeTasksLmRuntime",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksLmRuntime-1.5.0.xcframework.zip",
            checksum: "c40a6361c200ceed5743a05706b0212e56d89297a4443019d22e03879bf739a1"
        ),
        .binaryTarget(
            name: "MediaPipeTasksVision",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksVision-1.5.0.xcframework.zip",
            checksum: "30b5324bacd2a6eeaf5c60ff48450810f6986e31f3ba1f007ee946cd1d8ed396"
        ),
        .binaryTarget(
            name: "MediaPipeTasksText",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksText-1.5.0.xcframework.zip",
            checksum: "993171c56f86275576efc52c770504a04530de6b69036f2eef4d7704020a2563"
        ),
        .binaryTarget(
            name: "MediaPipeTasksAudio",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksAudio-1.5.0.xcframework.zip",
            checksum: "1b5edd7b0db1bc5ead14305706ecb6c6d92d0b108f57b58b7ddba7f25652f017"
        ),
        .binaryTarget(
            name: "MediaPipeTasksRetrieval",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksRetrieval-1.5.0.xcframework.zip",
            checksum: "acc1682d6bddafc841eae5425fd7102edc52f979da232a413311892a23dc092b"
        ),
        .binaryTarget(
            name: "MediaPipeTasksDecision",
            url: "https://dl.google.com/cpdc/20261217-205727/MediaPipeTasksDecision-1.5.0.xcframework.zip",
            checksum: "916c972ba285a138387589608d247efb5aaccca1c0ee4e5aaeab3c72c3377ca8"
        ),
        .target(
            name: "MediaPipeTasksLinker",
            path: "Sources/MediaPipeTasksCommon",
            resources: [
                .copy("PrivacyInfo.xcprivacy"),
            ]
        ),
    ]
)
