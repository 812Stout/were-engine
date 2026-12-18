# NanoVDB

Header-only library from OpenVDB 12.0.1 (github.com/AcademySoftwareFoundation/openvdb, `nanovdb/nanovdb`),
unmodified, Apache-2.0 (see LICENSE). Vendored because vcpkg's `openvdb[nanovdb]` feature requires the
CUDA toolkit, which Were does not need: the GPU side uses `PNanoVDB.h` from GLSL
(`shaders/fire_nanovdb.glsl`). The CUDA, Python, example and test directories are left out.
Keep the version in step with the `openvdb` port of the vcpkg baseline (src/fire/vdb_frame.cpp uses both).
