# GNB-SING-19F-2C-2: Constrained checkpoint extraction

## Scope and methodology

Interpret the pinned checkpoint's observed serialization subset as inert data using pickletools [3,4]. No checkpoint-supplied callable, Python unpickler or upstream deserializer is executed.

Recover required primitive configuration and model tensors, validate storage bounds, names, dimensions and dtypes against the pinned FALCON architecture [1,2].

Keep the extracted tensor archive private. Verify its round trip without pickle. No neural model instantiation, training, inference or deployment.

## Results

- complete: True
- checkpoint_identity_verified: True
- synthetic_tests_passed: 12
- constrained_extraction_complete: True
- strict_state_inventory_verified: True
- state_tensors: 71
- state_elements: 28939887
- extracted_artifact_sha256: 83e830ee4dd0a37e079db54f0e80aa3fea90ab4d475562542f2d8123ef75ef70
- runtime_qualified: False

## Limitations

This is a bounded parser for one pinned checkpoint, not a general-purpose safe pickle loader. Static tensor compatibility does not establish numerical model parity.

Actual head-only inference, output semantics, native clock verification and performance require a separate qualified ROCm execution.

Private noncommercial research scope remains unchanged. No model weights or restricted data are published.

No blind recognition or singing alignment acceptance has been established. The prospective recognition gate remains at least 98% normalized accuracy and zero unsupported hallucinations or word insertions.

AI assistance: ChatGPT.

## References

[1] Rousso, R., Cohen, E., and Keshet, J. (2026). Fully Differentiable Neural Forced Alignment via Soft Dynamic Programming.

https://doi.org/10.48550/arXiv.2606.25460

Acoustic architecture and reviewer motivation.
Speech-domain results do not validate singing.

[2] FALCON pinned author implementation.

https://github.com/MLSpeech/FALCON/tree/3d6e3d876ebaf2472757720d92222d55dd7410f8

Strict model tensor architecture.


[3] Python pickletools documentation.

https://docs.python.org/3/library/pickletools.html

Non-executing serialization opcode inspection.
Opcode inspection alone does not prove safe loading.

[4] GNB-SING-19F-2C-1, revision 1.

https://github.com/kaotickj/applied-computational-audio-research/tree/e7218bdcead609f52f694d9921888020624ba1d8/broadcast-station/experiments/GNB-SING-19F-2C-1/revisions/0001

Verified checkpoint identity and acquisition.


