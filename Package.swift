// swift-tools-version: 5.8

import PackageDescription

let package = Package(
    name: "MediaPipeTasks",
    platforms: [
        .iOS(.v15)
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
                "MediaPipeTasksLinker",
            ]
        ),
        .library(
            name: "MediaPipeTasksText",
            targets: [
                "MediaPipeTasksText",
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksLinker",
            ]
        ),
        .library(
            name: "MediaPipeTasksAudio",
            targets: [
                "MediaPipeTasksAudio",
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksLinker",
            ]
        ),
        .library(
            name: "MediaPipeTasksRetrieval",
            targets: [
                "MediaPipeTasksRetrieval",
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksLinker",
            ]
        ),
        .library(
            name: "MediaPipeTasksDecision",
            targets: [
                "MediaPipeTasksDecision",
                "MediaPipeTasksCommonBinary",
                "MediaPipeTasksLinker",
            ]
        ),
    ],
    dependencies: [],
    targets: [
        .binaryTarget(
            name: "MediaPipeTasksCommonBinary",
            url: "https://dl.google.com/cpdc/20261202-152103/MediaPipeTasksCommon-1.3.0.xcframework.zip",
            checksum: "a60b7c89a32e8abfda9f0872dc9123c6f1553c9f2f428a7907783f046ffc563a"
        ),
        .binaryTarget(
            name: "MediaPipeTasksVision",
            url: "https://dl.google.com/cpdc/20261202-152103/MediaPipeTasksVision-1.3.0.xcframework.zip",
            checksum: "d93cb1dfb570fb9dc5ee339825ab2f5f06013ab9d7e0b87efb4ae0c4084e2888"
        ),
        .binaryTarget(
            name: "MediaPipeTasksText",
            url: "https://dl.google.com/cpdc/20261202-152103/MediaPipeTasksText-1.3.0.xcframework.zip",
            checksum: "312eeb54b59e2d687f7fbff8afaada9d5410e41b3a617ed9fa92dd1be1e94687"
        ),
        .binaryTarget(
            name: "MediaPipeTasksAudio",
            url: "https://dl.google.com/cpdc/20261202-152103/MediaPipeTasksAudio-1.3.0.xcframework.zip",
            checksum: "cd80ed33773236eb3ff54a26bb50d9342ce7a020971034a4a21cc6f43a9ff282"
        ),
        .binaryTarget(
            name: "MediaPipeTasksRetrieval",
            url: "https://dl.google.com/cpdc/20261202-152103/MediaPipeTasksRetrieval-1.3.0.xcframework.zip",
            checksum: "b541258195797217288e02af5ecb03c4013d4f46d2eb5c7c505c81b6c73b99df"
        ),
        .binaryTarget(
            name: "MediaPipeTasksDecision",
            url: "https://dl.google.com/cpdc/20261202-152103/MediaPipeTasksDecision-1.3.0.xcframework.zip",
            checksum: "f125f886013d69d987bb235c420303fbc74e86bebd65b5bbf10a42608f5dd03d"
        ),
        .target(
            name: "MediaPipeTasksLinker",
            dependencies: [
                "MediaPipeTasksCommonBinary",
            ],
            path: "Sources/MediaPipeTasksCommon",
            resources: [
                .copy("PrivacyInfo.xcprivacy"),
            ],
            linkerSettings: [
                .linkedLibrary("c++"),
                // Required by the SQLite vector store behind SemanticRetriever.
                .linkedLibrary("sqlite3"),
                .linkedFramework("Accelerate"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreImage"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("QuartzCore"),
            ]
        ),
    ]
)
