# Sample image provenance

Bundled unmodified RGB sample photographs from scikit-image 0.26.0:

| File | Creator/source | Rights information in the source documentation |
|---|---|---|
| astronaut.png | NASA, photograph of astronaut Eileen Collins | Public domain; no known copyright restrictions |
| coffee.png | Rachel Michetti, courtesy of Pikolo Espresso Bar | CC0 |
| chelsea.png | Stefan van der Walt | CC0 |

Source: https://scikit-image.org/docs/stable/api/skimage.data.html

The original images have maximum dimension at most 640, so the preparation
script's thumbnail limit did not resize these samples. The puzzle-generation
pipeline performs its own documented crop and resize. No sample image was
used to train or fine-tune the CNN in this project.
