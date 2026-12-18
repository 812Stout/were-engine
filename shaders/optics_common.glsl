// The camera's optics: bloom (veiling glare), lens flare, vignette (src/renderer/camera_optics.h).
#ifndef OPTICS_COMMON_GLSL
#define OPTICS_COMMON_GLSL

#ifndef OPTICS_SET
#define OPTICS_SET 0
#endif

layout(set = OPTICS_SET, binding = 0, std140) uniform OpticsData {
    vec4 sunDirection;   // towards the key light; w = its angular radius
    vec4 sunColor;       // irradiance at the lens, pre-exposed; w = transmittance of clouds
    vec4 cameraPosition; // w = frame number
    vec4 sunNdc;         // xy = normalised device coordinates, z = 1 in front of the camera
    vec4 tanHalf;        // xy = tangents of the half field of view, z = sun state history weight
    vec4 resolution;     // xy = output, zw = flare image
    vec4 bloom;          // x = strength, y = scatter, z = vignette, w = chromatic aberration
    vec4 lens;           // x = f-number, y = aperture blades, z = rotation, w = blade curvature
    vec4 sensor;         // xy = half size (mm), z = focal length (mm), w = sensor plane (mm)
    vec4 flare;          // x = ghost intensity, y = starburst intensity, z = coating, w = film grain
    vec4 fireRect;       // pixels of the fire image that are valid: min xy, max xy
    vec4 fireScale;      // xy = fire image size, z = 1 when there is one, w = 1 with white balance
    vec4 balance[3];     // rows of the white balance matrix
} optics;

#ifndef OPTICS_SUN_ACCESS
#define OPTICS_SUN_ACCESS readonly
#endif
layout(set = OPTICS_SET, binding = 1, std430) OPTICS_SUN_ACCESS buffer OpticsSun {
    float visibility;    // of the sun's disc from the lens, smoothed over frames
    float initialised;
} sunState;

struct LensSurface {
    float radius;      // mm, 0 = the aperture stop
    float z;           // of the vertex
    float nBefore;
    float nAfter;      // refractive indices at 550 nm
    float semiAperture;
    float dispersion;  // change of the glass's index from 610 nm to 465 nm
    float dispersionAfter;
    float coating;     // centre wavelength of the anti-reflection coating (nm), 0 = cemented
};
struct LensGhost {
    uint first;        // reflects here, backwards ...
    uint second;       // ... then here, forwards (second < first)
    float stopA;       // paraxial height at the aperture stop = stopA * entrance height + stopB * slope
    float stopB;
};
layout(set = OPTICS_SET, binding = 2, std430) readonly buffer OpticsLens {
    uint surfaceCount;
    uint ghostCount;
    uint pad0;
    uint pad1;
    LensSurface surfaces[16];
    LensGhost ghosts[64];
} lensData;

const float OPTICS_PI = 3.14159265358979;
const uint kFlareGrid = 20u; // cells per side of a ghost's ray grid

#endif
