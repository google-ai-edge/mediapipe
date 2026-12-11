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
            url: "https://dl.google.com/cpdc/20261211-085441/MediaPipeTasksCommon-1.4.0.xcframework.zip",
            checksum: "9f97eae4fbf608692e7d412be9f5143542eedef42cac8a033b581d6a9d1ee9f6"
        ),
        .binaryTarget(
            name: "MediaPipeTasksVision",
            url: "https://dl.google.com/cpdc/20261211-085441/MediaPipeTasksVision-1.4.0.xcframework.zip",
            checksum: "05de3d0dc8fe2ee7493c95562b9e6745e9749cff29dedcb7bd13c0cdbf86e62c"
        ),
        .binaryTarget(
            name: "MediaPipeTasksText",
            url: "https://dl.google.com/cpdc/20261211-085441/MediaPipeTasksText-1.4.0.xcframework.zip",
            checksum: "51bf3e01b98e0ff753b583c5d292f3f5be687774fea7678748fc2ef36532772d"
        ),
        .binaryTarget(
            name: "MediaPipeTasksAudio",
            url: "https://dl.google.com/cpdc/20261211-085441/MediaPipeTasksAudio-1.4.0.xcframework.zip",
            checksum: "b157f117e67d3797300fbf726535657c8596229cd4c606252fa5da7b78b8eb46"
        ),
        .binaryTarget(
            name: "MediaPipeTasksRetrieval",
            url: "https://dl.google.com/cpdc/20261211-085441/MediaPipeTasksRetrieval-1.4.0.xcframework.zip",
            checksum: "51cf6c668c63a0b478a496f8e3bcb86d1817e9973ebad045a33a498040070413"
        ),
        .binaryTarget(
            name: "MediaPipeTasksDecision",
            url: "https://dl.google.com/cpdc/20261211-085441/MediaPipeTasksDecision-1.4.0.xcframework.zip",
            checksum: "82b1e59061b1eb658d491a14171dce5dab22b8458781e35d37755d416ba9349f"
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
                .linkedFramework("ImageIO"),
                .linkedFramework("Metal"),
                .linkedFramework("QuartzCore"),
                .linkedFramework("AppKit", .when(platforms: [.macOS])),
                .linkedFramework("UIKit", .when(platforms: [.iOS])),
            ]
        ),
    ]
)
