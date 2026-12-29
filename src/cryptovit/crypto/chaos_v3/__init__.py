"""Phase 3 ``cv_chaos_v3``: the original S0 generator and S1 transform.

Ported in P3 from the preservation snapshot ``CryptoVIT-phase3-preservation``.
The algorithm, constants and step order are unchanged; only module paths differ.
See ``P3_SOURCE_COMPARISON.md`` for the exact line-by-line changes.

Name map to the original Phase 3 files:

* ``generator``     = ``src/cryptovit/encryption/hyperchaotic.py``
* ``key_schedule``  = ``src/cryptovit/encryption/key_schedule.py``
* ``transform``     = ``src/cryptovit/encryption/transform_v3.py``
* ``dna``           = ``src/cryptovit/encryption/dna.py`` (byte-identical copy)

Submodules are not imported here, so ``import cryptovit.crypto`` stays cheap.
Use them directly:

    from cryptovit.crypto.chaos_v3 import transform

    cipher = transform.encrypt_image(image, key, split_id, index)
    image = transform.decrypt_image(cipher, key, split_id, index)

``cv_chaos_v3`` is a research transform, not a cryptosystem. It gives no
confidentiality, authentication or semantic-security guarantee.
"""
