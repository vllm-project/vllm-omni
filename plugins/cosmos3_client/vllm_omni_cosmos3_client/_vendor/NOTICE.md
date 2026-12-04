# LIBERO runtime provenance

This private runtime derives from LIBERO (https://github.com/Lifelong-Robot-Learning/LIBERO) and retains its original MIT license in `libero/LICENSE`. The restored snapshot already adapts imports to the client-private namespace and resolves resources relative to the installed package. Its exact contents are recorded by per-file SHA256 in `RESOURCE_MANIFEST.json`; an upstream commit identifier for this adapted snapshot has not been recovered.

Only the four documented suites and their referenced original meshes/textures are bundled. No texture downsampling, mesh changes, training data or generated caches are included. LIBERO-90 requires additional resources.

The existing local vector-environment implementation uses cloudpickle for locally supplied environment factories. It is retained for client multi-environment compatibility. Repository pre-commit exclusions apply only to this fixed third-party subtree so that project lint/SPDX rewriting does not alter its source or license. First-party client and server code retain the normal checks.
