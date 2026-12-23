/// Small to large. The large one needs about 4 GB of memory.
pub const MODELS: [Model; 3] = [
    Model {
        name: "base",
        repository: "openai/whisper-base",
        revision: "e37978b90ca9030d5170a5c07aadb050351a65bb",
        megabytes: 290,
        sha256: "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b",
        about: "fast, good for clear English",
    },
    Model {
        name: "small",
        repository: "openai/whisper-small",
        revision: "973afd24965f72e36ca33b3055d56a652f456b4d",
        megabytes: 967,
        sha256: "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
        about: "a good balance, works for most languages",
    },
    Model {
        name: "large-v3-turbo",
        repository: "openai/whisper-large-v3-turbo",
        revision: "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        megabytes: 1618,
        sha256: "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1",
        about: "the best one, slow without a fast processor",
    },
];
