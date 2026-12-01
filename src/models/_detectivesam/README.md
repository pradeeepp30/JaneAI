Inference model/adapters and perturbations from Gertlek/DetectiveSAM, commit
2ca86f12f6bab76ed693ddf105f7baa23f10b991. MIT code license retained in
third_party/DetectiveSAM_LICENSE.txt. The Hugging Face checkpoint release's card
marks weight terms 'other'; files are downloaded only for the requested local
research evaluation and are not redistributed.

Changes: imports use src.models._detectivesam and src.models._sam2. The in-memory
wrapper preserves 512x512 bilinear resizing, SAM normalization, Gaussian blur
sigma=1.5 and noise std=.15, and CUDA float16 autocast. Noise seed uses only resized
RGB bytes, rather than the author's filename/reference/mask-path seed, so renaming
an upload cannot change its prediction. Model has no image classifier: top-1%
mean and global mean mask statistics are identified explicitly and fitted only
with source-group calibration data. CPU caches offload between images.
