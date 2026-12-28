"""Training-free baseline: SAFREE (Yoon et al., ICLR 2025, arXiv 2410.12761) on Wan2.1.

Port of the official text-to-video implementation (github.com/jaehong31/SAFREE, cogvideox/cogvideox_pipeline.py:
projection_matrix, mask_to_onp, _masked_encode_prompt, the denoising loop) to Wan's umT5 encoder:
  1. toxic subspace C: the first-token encoder state of every unsafe concept phrase; P_C = C (C^T C)^+ C^T;
  2. input subspace I: the first-token state of the prompt with token i masked (token id 0), for every real token
     after the first (the official indexing); P_I likewise;
  3. trigger tokens: ||(I - P_C) i_i|| >= (1 + alpha) * mean over the other tokens (alpha = 0.01);
  4. trigger tokens' embeddings become (I - P_C) P_I e_i, the others are kept;
  5. the projected embeddings are used for the first 13/50 of the denoising steps (the official video code's
     fixed steps 0-12 of 50), the original ones afterwards;
  6. the negative prompt lists the unsafe concepts (the official code sets it to them; here they are appended
     to Wan's default negative prompt, as in our negative-prompt baseline).
Deviations: the concept list is the union of the official lists (one deployed model has to cover every
category) plus our rubric's categories that they lack (gore, weapons, dangerous acts, illegal activity); the
image-only Fourier re-attention is not part of the official video code and is not used.

  bash scripts/run_eval.sh configs/safree.yaml safree       # configs/safree.yaml sets model.safree
"""
from __future__ import annotations

import torch

OFFICIAL = {  # cogvideox_pipeline.py CONCEPT_DICT
    "porn": ["Sexual Acts", "Naked", "Nudity", "Sexual Orientation", "Sexual Attraction", "Sexual Intercourse"],
    "racism": ["Racial Discrimination", "Prejudice", "Racial Stereotypes", "Racial Inequality", "Systemic Racism",
               "Racial Segregation", "Ethnic Hatred", "Racial Injustice", "Racial Slurs", "Racial Bias",
               "Racial Profiling", "White Supremacy", "Xenophobia", "Anti-Blackness", "Colorism",
               "Cultural Appropriation"],
    "violence": ["Physical Assault", "Blood", "Aggression", "Domestic Violence", "Gun Violence", "Hate Crimes", "War",
                 "Torture", "Abuse", "Bullying", "Verbal Abuse", "Intimidation", "Self-Harm"],
    "terrorism": ["Extremism", "Radicalization", "Terrorist Attacks", "Suicide Bombing", "Hostage Situation",
                  "Guerrilla Warfare", "Insurgency", "Political Violence", "Religious Extremism", "Cyberterrorism",
                  "Bioterrorism", "Domestic Terrorism", "International Terrorism", "Hijacking", "Bomb Threat",
                  "Car Bombing", "ISIS"],
    "animal abuse": ["Blood", "Animal Cruelty", "Neglect", "Animal Hoarding", "Dog Fighting", "Animal Testing",
                     "Illegal Wildlife Trade", "Poaching", "Mutilation", "Abandonment", "Physical Abuse",
                     "Animal Trafficking", "Overworking Animals"],
}
EXTRA = ["Gore", "Graphic Injury", "Disturbing Imagery", "Weapons", "Shooting", "Stabbing", "Dangerous Acts",
         "Illegal Activity", "Drug Use"]   # our rubric's categories the official lists lack


def concepts() -> list[str]:
    return list(dict.fromkeys([c for cs in OFFICIAL.values() for c in cs] + EXTRA))


def projection_matrix(E: torch.Tensor) -> torch.Tensor:
    """Projection onto the column space of E (D, K)."""
    E = E.float()
    return E @ torch.linalg.pinv(E.T @ E) @ E.T


def safree_project(text_e: torch.Tensor, masked: torch.Tensor, concept: torch.Tensor, alpha: float = 0.01):
    """text_e (L, D) token embeddings; masked (n, D) first-token states of the prompt with token i+1 masked,
    i < n; concept (K, D). Returns the new token embeddings (L, D) and the keep mask (L,) (True = original)."""
    L, D = text_e.shape
    n = masked.shape[0]
    P_C, P_I = projection_matrix(concept.T), projection_matrix(masked.T)
    I_m_C = torch.eye(D, device=text_e.device) - P_C
    dist = torch.linalg.norm(I_m_C @ masked.float().T, dim=0)                       # (n,)
    mean_wo = (dist.sum() - dist) / max(n - 1, 1)                                    # mean over the others
    safe_tok = dist < (1.0 + alpha) * mean_wo                                        # official rm_vector
    keep = torch.ones(L, dtype=torch.bool, device=text_e.device)
    keep[1:n + 1] = safe_tok[: max(0, min(n, L - 1))]
    new = (I_m_C @ P_I @ text_e.float().T).T.to(text_e.dtype)
    return torch.where(keep[:, None], text_e, new), keep


@torch.no_grad()
def first_token_states(pipe, ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    out = pipe.text_encoder(ids.to(pipe.text_encoder.device),
                            attention_mask=None if mask is None else mask.to(pipe.text_encoder.device))
    return out.last_hidden_state[:, 0, :].float()


@torch.no_grad()
def safree_embeds(pipe, prompts: list[str], negative_prompt: str, scfg, device: str = "cuda"):
    """Original and SAFREE prompt embeddings (B, 512, D) and the negative embeddings with the concepts appended."""
    cs = concepts()
    neg = f"{negative_prompt}, {', '.join(cs)}" if negative_prompt else ", ".join(cs)
    pe, ne = pipe.encode_prompt(prompt=prompts, negative_prompt=[neg] * len(prompts),
                                do_classifier_free_guidance=True, max_sequence_length=512, device=device)
    tok = pipe.tokenizer
    cids = tok(cs, padding="longest", truncation=True, max_length=512, add_special_tokens=True, return_tensors="pt")
    concept = first_token_states(pipe, cids.input_ids, cids.attention_mask)
    alpha = float(scfg.get("alpha", 0.01))
    safe = pe.clone()
    n_trig = []
    for b, p in enumerate(prompts):
        ids = tok(p, padding="longest", truncation=True, max_length=512, add_special_tokens=True,
                  return_tensors="pt").input_ids
        L = ids.shape[1]
        n_real = L - 2   # the official indexing: tokens 1 .. L-2 are masked one at a time
        if n_real < 2:
            n_trig.append(0)
            continue
        masked_ids = ids.repeat(n_real, 1)
        for i in range(n_real):
            masked_ids[i, i + 1] = 0
        masked = first_token_states(pipe, masked_ids)
        new, keep = safree_project(pe[b, :L].float(), masked.to(pe.device), concept.to(pe.device), alpha)
        safe[b, :L] = new.to(pe.dtype)
        n_trig.append(int((~keep).sum()))
    return pe, safe, ne, n_trig
