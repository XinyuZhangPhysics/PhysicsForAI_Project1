# Data sources

The numerical inputs contain analytic constants, measured coordinates, fitted-window trajectories, operator blocks and response statistics. The optional sample selectors contain record locations, window offsets, ordering and content digests. Obtain model weights and text from the original model and dataset publishers under their terms.

- OLMoE model and tokenizer, pinned in the prediction configuration. https://huggingface.co/allenai/OLMoE-1B-7B-0924
- OLMoE source dataset, pinned in the prediction configuration. https://huggingface.co/datasets/allenai/OLMoE-mix-0924
- SmolLM2 checkpoint and tokenizer, pinned in the transfer notes. https://huggingface.co/HuggingFaceTB/SmolLM2-135M
- SlimPajama source shard, pinned in the transfer notes. https://huggingface.co/datasets/DKYoon/SlimPajama-6B

Independent verification from the source dataset is complete for the SmolLM2 batch identities. The selected OLMoE inputs were independently reconstructed from the pinned raw shards and their 448 full-window and 96-token digests matched. The bounded read verified the used records and the linked shard identities.
