# Generated sky asset report

Produced by tools/sky_assets (offline, CPU). Inputs are never modified.

## Inputs

```
Catalogue bsc5.json: 9096 entries, 9096 stars with positions and V, 0 without (novae / non-stellar entries removed from BSC5), 310 without B-V (B-V 0.6 assumed)
EXR starmap_2020_4k.exr: 4096 x 2048, channels B G R, HALF, ZIP (16-line blocks), scanline, no chromaticities attribute (assumed linear Rec.709/sRGB primaries)

Milky Way map projection test (catalogue positions vs map peaks):
convention 0: mean log10 contrast at the 200 brightest catalogue stars 1.89435
convention 1: mean log10 contrast at the 200 brightest catalogue stars 0.40825
convention 2: mean log10 contrast at the 200 brightest catalogue stars 0.481906
convention 3: mean log10 contrast at the 200 brightest catalogue stars 0.46968
-> chosen: RA 0h at the centre, RA increasing to the left (sky seen from inside)

Photometric calibration (aperture photometry of 2713 catalogue stars V 3.0-5.5):
  map flux per unit relative V flux (median): 0.000243545 (interquartile 0.000206757 .. 0.000278835)
  log10 flux vs V slope: -0.311533 (ideal -0.4: the map is linear in flux if close)
  scale to renderer radiance units: 1.95549e-06 (V=0 star = 2.54e-06 lux, 1 unit = 5333.33 lux)

Catalogue stars removed from the map: 9096; their share of the map's total flux: 0.0757184
Total diffuse starlight + Milky Way (catalogue stars removed), integrated over the sphere: 0.0019537 lux x sr
Surface brightness of the cleaned map (V-equivalent, mag/arcsec^2): median 22.8161, 95th percentile 20.7493, 99.9th 19.2314
  galactic centre (RA 266.4, Dec -28.9): 20.7572
  Sagittarius star cloud (RA 271, Dec -27): 18.9482
  north galactic pole (RA 192.9, Dec 27.1): 23.7595
  Cygnus (RA 305, Dec 40): 21.4517
TIFF lroc_color_16bit_srgb_4k.tif: 4096 x 2048, 3 x 16 bit unsigned, compression LZW, ICC profile 'sRGB IEC61966-2.1'
TIFF ldem_16.tif: 5760 x 2880, 1 x 32 bit float, compression none

Moon colour map: sRGB decoded with the IEC 61966-2.1 transfer function; mean linear luminance (area weighted) 0.482298 (near side 0.431189); stored normalised to near-side mean 1 (an albedo pattern, not absolute reflectance -
  the engine anchors the disc's brightness to the lunar photometric phase law instead).
Moon elevation: -8.9815 .. 10.6855 km relative to the 1737.4 km sphere; normals from central differences at 2048 x 1024 (~5.3 km/px at the equator); steepest slope at that resolution 83.0565 deg. Relief not exaggerated.
```
