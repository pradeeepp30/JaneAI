Vendored inference architecture from grip-unina/TruFor at
ae54475df6f41a491d7615100feb19263dec13f7, test_docker/src/models/.

Authors: Fabrizio Guillaro and Davide Cozzolino / GRIP-UNINA.
The parent license restricts use to informational and nonprofit purposes.
Full terms: third_party/TruFor_LICENSE.txt and TruFor_CMX_LICENSE.txt.

Local changes: package __init__ files and relative DnCNN import in
cmx/builder_np_conf.py. The adapter always sets PRETRAINED empty, avoiding the
upstream training-only loaders, and strictly loads verified safetensors instead.
Native inference normalization is /256 (not /255). No downloaded Python code is
executed at runtime. See src/models/local_edits.py and scripts/install_trufor.py.
