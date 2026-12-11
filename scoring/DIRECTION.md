# Direction

Work on lossy storage of KV caches for a fixed model. Directions in scope:
- transforms and learned bases;
- quantization, vector quantization and bit allocation;
- entropy coding and rate control;
- exploiting structure across tokens, heads or layers;
- treating keys and values differently;
- adapting precision per position.

Out of scope:
- changing the model or fine-tuning it;
- changing the evaluation contexts or the uncompressed sink/window positions;
- recomputing the cache from text or token ids;
- hiding information outside the counted payload;
- codecs whose state is fitted to evaluation material.
