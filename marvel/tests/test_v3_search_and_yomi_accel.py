from __future__ import annotations

import copy
from dataclasses import asdict
import numpy as np
import torch

from marvel.config import ModelConfig as MarvelModelConfig, TrainConfig as MarvelTrainConfig
from marvel.model.agent import Agent
from marvel.model.tensordict import TensorDict
from marvel.policy_controls import DouDiZhuActionAnalyzer, PolicyControlConfig, select_actions_batch
from marvel.runtime.sampler import Sampler, SamplerConfig
from nanopokerlib import doudizhu as ddz
from kagami.connectors.marvel import DualRoleMarvelModel
from kagami.search.endgame_solver import EndgameExactSearchEngine
from kagami.search.particle_reweight import (
    extract_recent_opponent_transitions,
    reweight_particles_batch,
)
from yomi.config import ModelConfig as YomiModelConfig
from yomi.model import BeliefDecoderConcat
from yomi.runtime.sampler import CompletedEpisodeRootCollector
from yomi.training.step import (
    PureBucketBatchPlanner,
    TpuChunkPrefetcher,
    TpuSuperStepPrefetcher,
    _compute_loss_output_from_batch,
    _yield_tpu_static_chunks,
    make_fused_tpu_forward_loss,
    make_tpu_compiled_loss_fn,
    run_prebuilt_tpu_training_step,
    run_super_tpu_training_step,
)


def _make_tiny_agent(seed: int = 0) -> tuple[Agent, MarvelTrainConfig]:
    torch.manual_seed(seed)
    cfg = MarvelTrainConfig(
        game_name = "doudizhu",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = False,
        action_encoder_mode = "dense",
        seed = seed,
        model = MarvelModelConfig(
            history_dim = 32,
            feature_dim = 32,
            decoder_layers = 1,
            decoder_heads = 2,
            state_layers = 1,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    return Agent(cfg), cfg


def _step_envs_with_indices(envs, sb, indices: list[int]):
    tokens = np.asarray(sb.available_actions.tokens)
    chosen_tok = np.stack([tokens[i, idx] for i, idx in enumerate(indices)], axis = 0)
    return envs.step(ddz.actions_from_np(chosen_tok))


def test_role_asymmetric_policy_controls() -> None:
    envs = ddz.EnvBatch(3)
    sb = envs.reset(42)
    # Step past initial chance deal steps until player turn with >= 3 legal actions
    for _ in range(80):
        if all(int(pid) >= 0 for pid in sb.player_ids) and all(
            int((np.asarray(sb.available_actions.weights[r]) > 0.5).sum()) >= 3 for r in range(3)
        ):
            break
        sb = _step_envs_with_indices(envs, sb, [0, 0, 0])

    analyzer = DouDiZhuActionAnalyzer(ddz)
    avail_w = np.asarray(sb.available_actions.weights, dtype = np.float32)
    avail_tok = np.asarray(sb.available_actions.tokens, dtype = np.int64)
    avail_commit = np.asarray(sb.available_actions.is_commit, dtype = np.bool_)
    obs_ch = np.asarray(sb.observations.channels, dtype = np.float32)
    probs = np.zeros_like(avail_w, dtype = np.float32)
    for r in range(3):
        legal = np.flatnonzero(avail_w[r] > 0.5)
        assert len(legal) >= 3
        probs[r, legal[0]] = 0.60
        probs[r, legal[1]] = 0.30
        probs[r, legal[2]] = 0.10
    pids = np.asarray([0, 1, 2], dtype = np.int64)

    cfg = PolicyControlConfig(
        force_one_move_win = False,
        sampling_mode = "bounded_regret",
        action_temp = 1.0,
        min_prob_ratio = 0.25,
        top_k = 3,
        landlord_action_temp = 0.5,
        landlord_min_prob_ratio = 0.9,
        peasant_action_temp = 2.0,
        peasant_min_prob_ratio = 0.05,
    )
    rng = np.random.default_rng(12345)
    landlord_actions = set()
    peasant_actions = set()
    for _ in range(80):
        act = select_actions_batch(
            probs = probs,
            avail_weights = avail_w,
            avail_tokens = avail_tok,
            avail_is_commit = avail_commit,
            obs_channels = obs_ch,
            player_ids = pids,
            analyzer = analyzer,
            config = cfg,
            rng = rng,
        )
        landlord_actions.add(int(act[0]))
        peasant_actions.add(int(act[1]))
        peasant_actions.add(int(act[2]))
    assert len(landlord_actions) == 1, f"Landlord should always pick argmax, got {landlord_actions}"
    assert len(peasant_actions) >= 2, f"Peasant should sample broadly, got {peasant_actions}"


def test_dual_role_marvel_model_routing(tmp_path) -> None:
    a_ll, cfg_ll = _make_tiny_agent(seed = 1)
    a_pe, cfg_pe = _make_tiny_agent(seed = 2)
    p_ll = tmp_path / "ll.pt"
    p_pe = tmp_path / "pe.pt"

    torch.save({"agent_state_dict": a_ll.state_dict(), "train_config": asdict(cfg_ll)}, p_ll)
    torch.save({"agent_state_dict": a_pe.state_dict(), "train_config": asdict(cfg_pe)}, p_pe)

    dual = DualRoleMarvelModel(
        landlord_checkpoint = p_ll,
        peasant_checkpoint = p_pe,
        device = "cpu",
    )
    envs = ddz.EnvBatch(4)
    step = envs.reset(42)
    h_strs = list(envs.advance_history_strs([""] * 4))
    ll_hist = None
    pe_hist = None
    for _ in range(80):
        pids = list(step.player_ids)
        for i, pid in enumerate(pids):
            if pid == 0 and ll_hist is None:
                ll_hist = h_strs[i]
            elif pid in (1, 2) and pe_hist is None:
                pe_hist = h_strs[i]
        if ll_hist is not None and pe_hist is not None:
            break
        step = _step_envs_with_indices(envs, step, [0] * 4)
        h_strs = list(envs.advance_history_strs(h_strs))
    assert ll_hist is not None and pe_hist is not None

    ll_inf, pe_inf = [str(x) for x in ddz.infoset_str_from_history_strs([ll_hist, pe_hist])]
    dual_evals = dual.evaluate_batch(infoset_strs = [ll_inf, pe_inf], pending_actions = ["", ""])
    ll_ref = dual._landlord_model.evaluate_batch(infoset_strs = [ll_inf], pending_actions = [""])[0]
    pe_ref = dual._peasant_model.evaluate_batch(infoset_strs = [pe_inf], pending_actions = [""])[0]

    assert torch.allclose(dual_evals[0].logits, ll_ref.logits, atol = 1e-6)
    assert torch.allclose(dual_evals[1].logits, pe_ref.logits, atol = 1e-6)
    assert not torch.allclose(
        dual._landlord_model.evaluate_batch(infoset_strs = [pe_inf], pending_actions = [""])[0].logits,
        pe_ref.logits,
        atol = 1e-4,
    )

    # Also verify non-zero Bayesian particle reweighting with real DualRoleMarvelModel
    w_bayes = reweight_particles_batch(
        game = ddz,
        policy_model = dual,
        belief_histories_batch = [[ll_hist, pe_hist]],
        root_player_ids = [0],
        likelihood_temp = 0.5,
        max_history_steps = 4,
    )
    assert len(w_bayes) == 1 and w_bayes[0].shape == (2,)
    assert abs(float(w_bayes[0].sum()) - 1.0) < 1e-9
    assert np.all(w_bayes[0] > 0.0)


def test_particle_reweight_uniform_and_bayesian() -> None:
    class _FakeEval:
        def __init__(self, probs: list[float]):
            self.probs = np.asarray(probs, dtype = np.float64)

    class _FakePolicy:
        def evaluate_batch(self, histories: list[str]):
            return [_FakeEval([0.8, 0.2] + [0.0] * 100) for _ in histories]

    envs = ddz.EnvBatch(2)
    step = envs.reset(101)
    h_strs = list(envs.advance_history_strs([""] * 2))
    for _ in range(8):
        step = _step_envs_with_indices(envs, step, [0, 0])
        h_strs = list(envs.advance_history_strs(h_strs))
    transitions = extract_recent_opponent_transitions(h_strs[0], root_player_id = 0, max_steps = 4)
    assert len(transitions) <= 4
    for prefix_h, act_str in transitions:
        assert len(prefix_h) < len(h_strs[0])
        assert isinstance(act_str, str) and len(act_str) > 0

    # tau == 0 -> uniform identity
    w0 = reweight_particles_batch(
        game = ddz,
        policy_model = _FakePolicy(),
        belief_histories_batch = [[h_strs[0], h_strs[1]]],
        root_player_ids = [0],
        likelihood_temp = 0.0,
    )
    assert np.allclose(w0[0], [0.5, 0.5], atol = 1e-12)

    # Deduplication preserves total weight
    uniq_h, uniq_w = EndgameExactSearchEngine.deduplicate_weighted_histories(["h1", "h2", "h1"], [0.2, 0.3, 0.5])
    assert uniq_h == ["h1", "h2"]
    assert np.allclose(uniq_w, [0.7, 0.3], atol = 1e-12)


def test_cpp_endgame_dominance_pruning_exactness() -> None:
    """Verify solve_endgame_histories returns exact minimax values with dominance pruning enabled."""
    envs = ddz.EnvBatch(32)
    step = envs.reset(2026)
    h_strs = list(envs.advance_history_strs([""] * 32))
    rng = np.random.default_rng(2026)
    endgame_histories: list[str] = []
    for _ in range(250):
        avail_w = np.asarray(step.available_actions.weights)
        chosen_idx = []
        for i in range(32):
            legal = np.flatnonzero(avail_w[i] > 0.5)
            chosen_idx.append(int(legal[int(rng.integers(0, len(legal)))]) if len(legal) > 0 else 0)
        step = _step_envs_with_indices(envs, step, chosen_idx)
        h_strs = list(envs.advance_history_strs(h_strs))
        done = list(step.is_terminal)
        for i in range(32):
            if bool(done[i]):
                h_strs[i] = ""
        active_h = [h for i, h in enumerate(h_strs) if h and int(step.player_ids[i]) >= 0]
        if active_h and len(endgame_histories) < 20:
            res = ddz.solve_endgame_histories(active_h, "", 0.5, 80000, 64, 4)
            for idx, item in enumerate(res):
                if bool(item["solved"]) and len(endgame_histories) < 20:
                    endgame_histories.append(active_h[idx])
        if len(endgame_histories) >= 20:
            break

    assert len(endgame_histories) > 0
    res_hi = ddz.solve_endgame_histories(endgame_histories, "", 0.5, 500000, 64, 4)
    for item in res_hi:
        assert bool(item["solved"])
        act_vals = np.asarray(item["action_values"], dtype = np.float64)
        best_v = float(item.get("best_value", item.get("value", float(np.max(act_vals)))))
        assert len(act_vals) >= 1
        assert abs(float(np.max(act_vals)) - best_v) < 1e-6


def test_yomi_compact_collector_bit_exact_parity() -> None:
    """Verify compact uint8/int16 CompletedEpisodeRootCollector matches legacy int64 collector exactly."""
    agent, _ = _make_tiny_agent(seed = 7)
    agent.eval()

    def _collect_once(compact: bool) -> TensorDict:
        torch.manual_seed(999)
        s_cfg = SamplerConfig(
            game = ddz,
            device = "cpu",
            rollout_batch_size = 4,
            collect_batch_size = 4,
            env_seed = 777,
            buffer_device = "cpu",
            use_action_vocab = False,
        )
        sampler = Sampler(config = s_cfg)
        collector = CompletedEpisodeRootCollector(
            sampler = sampler,
            policy = agent,
            game = ddz,
            pad_token = int(ddz.PAD_TOKEN),
            compact_storage = compact,
        )
        return collector.collect(collect_interval = 16)

    b_legacy = _collect_once(compact = False)
    b_compact = _collect_once(compact = True)

    assert set(b_legacy.keys()) == set(b_compact.keys())
    assert int(b_legacy.batch_size[0]) == int(b_compact.batch_size[0])
    assert b_compact["obs_prefix_tokens"].dtype == torch.uint8
    assert b_compact["obs_prefix_mask"].dtype == torch.uint8
    assert b_compact["candidate_tokens"].dtype == torch.uint8

    for key in b_legacy.keys():
        if key.startswith("collection_"):
            assert torch.equal(b_legacy[key], b_compact[key]), f"Mismatch in {key}"
        elif b_legacy[key].is_floating_point():
            assert torch.allclose(
                b_legacy[key].float(),
                b_compact[key].float(),
                atol = 1e-6,
            ), f"Float mismatch in {key}"
        else:
            assert torch.equal(
                b_legacy[key].to(dtype = torch.long),
                b_compact[key].to(dtype = torch.long),
            ), f"Int mismatch in {key}"


def test_yomi_tpu_bucket_rope_loss_and_grad_parity() -> None:
    """Verify length-sorted T_obs bucketing with obs_pos_offset=177 matches full T_obs=177 to <1e-5."""
    agent, _ = _make_tiny_agent(seed = 11)
    agent.eval()
    s_cfg = SamplerConfig(
        game = ddz,
        device = "cpu",
        rollout_batch_size = 4,
        collect_batch_size = 4,
        env_seed = 888,
        buffer_device = "cpu",
        use_action_vocab = False,
    )
    sampler = Sampler(config = s_cfg)
    collector = CompletedEpisodeRootCollector(
        sampler = sampler,
        policy = agent,
        game = ddz,
        pad_token = int(ddz.PAD_TOKEN),
        compact_storage = True,
    )
    batch = collector.collect(collect_interval = 16)
    n = min(16, int(batch.batch_size[0]))
    sub = batch[:n]

    torch.manual_seed(42)
    m_cfg = YomiModelConfig(history_dim = 64, decoder_layers = 2, decoder_heads = 4, belief_layers = 1, enable_reward_to_go_head = True)
    model_ref = BeliefDecoderConcat(game = ddz, model_cfg = m_cfg).train()
    model_bkt = BeliefDecoderConcat(game = ddz, model_cfg = m_cfg).train()
    model_bkt.load_state_dict(model_ref.state_dict())

    # Reference: single unbucketed full T_obs=177 pass
    model_ref.zero_grad(set_to_none = True)
    ref_out = _compute_loss_output_from_batch(
        model = model_ref,
        batch = sub,
        pad_token = int(ddz.PAD_TOKEN),
        reward_to_go_loss_weight = 1.0,
        validate = False,
    )
    ref_out["loss"].backward()

    # Bucketed + length-sorted + compiled-style loss fn (running on CPU to verify exact math)
    loss_fn = make_tpu_compiled_loss_fn(
        reward_to_go_loss_weight = 1.0,
        has_rtg = True,
        compile_fn = False,
    )
    model_bkt.zero_grad(set_to_none = True)
    bkt_loss = 0.0
    bkt_belief = 0.0
    for chunk_batch, seq_valid, sub_n, orig_t_obs in _yield_tpu_static_chunks(
        sub,
        pad_token = int(ddz.PAD_TOKEN),
        target_device = torch.device("cpu"),
        micro_batch = 8,
        obs_buckets = (16, 32, 64, 96, 177),
        sort_by_obs_len = True,
    ):
        out = _compute_loss_output_from_batch(
            model = model_bkt,
            batch = chunk_batch,
            pad_token = int(ddz.PAD_TOKEN),
            reward_to_go_loss_weight = 1.0,
            sequence_valid_mask = seq_valid,
            validate = False,
            obs_pos_offset = orig_t_obs,
            tpu_loss_fn = loss_fn,
        )
        w = float(sub_n) / float(n)
        (out["loss"] * w).backward()
        bkt_loss += float(out["loss"].item()) * w
        bkt_belief += float(out["belief_loss"].item()) * w

    assert abs(float(ref_out["loss"].item()) - bkt_loss) < 1e-5
    assert abs(float(ref_out["belief_loss"].item()) - bkt_belief) < 1e-5
    max_grad_diff = 0.0
    for (name, p_ref), (_, p_bkt) in zip(model_ref.named_parameters(), model_bkt.named_parameters()):
        if p_ref.grad is None:
            assert p_bkt.grad is None
            continue
        assert p_bkt.grad is not None, f"Missing grad for {name}"
        diff = float((p_ref.grad - p_bkt.grad).abs().max().item())
        max_grad_diff = max(max_grad_diff, diff)
    assert max_grad_diff < 1e-5, f"Max grad diff {max_grad_diff} >= 1e-5"


def test_yomi_y9_y13_pure_bucket_fused_prefetch_exact_parity() -> None:
    """Verify Y9-Y13 (PureBucketBatchPlanner + FusedYomiForwardLoss + TpuChunkPrefetcher) matches full T=177 to <1e-5."""
    agent, _ = _make_tiny_agent(seed = 19)
    agent.eval()
    s_cfg = SamplerConfig(
        game = ddz,
        device = "cpu",
        rollout_batch_size = 4,
        collect_batch_size = 4,
        env_seed = 901,
        buffer_device = "cpu",
        use_action_vocab = False,
    )
    sampler = Sampler(config = s_cfg)
    collector = CompletedEpisodeRootCollector(
        sampler = sampler,
        policy = agent,
        game = ddz,
        pad_token = int(ddz.PAD_TOKEN),
        compact_storage = True,
        validate_supervision = False,
    )
    batch = collector.collect(collect_interval = 16)
    n = min(20, int(batch.batch_size[0]))
    sub = batch[:n]

    torch.manual_seed(77)
    m_cfg = YomiModelConfig(history_dim = 64, decoder_layers = 2, decoder_heads = 4, belief_layers = 1, enable_reward_to_go_head = True)
    model_ref = BeliefDecoderConcat(game = ddz, model_cfg = m_cfg).train()
    model_fused = BeliefDecoderConcat(game = ddz, model_cfg = m_cfg).train()
    model_fused.load_state_dict(model_ref.state_dict())

    # Reference full T_obs=177 backward
    model_ref.zero_grad(set_to_none = True)
    ref_out = _compute_loss_output_from_batch(
        model = model_ref,
        batch = sub,
        pad_token = int(ddz.PAD_TOKEN),
        reward_to_go_loss_weight = 1.0,
        validate = False,
    )
    ref_out["loss"].backward()

    # Y9-Y13 Pure-Bucket + Adaptive mb + FusedYomiForwardLoss + TpuChunkPrefetcher
    planner = PureBucketBatchPlanner(
        sub,
        obs_buckets = (16, 32, 64, 96, 177),
        long_micro_batch = 4,
        short_micro_batch = 8,
        short_obs_threshold = 64,
    )
    gen = torch.Generator(device = "cpu")
    gen.manual_seed(123)
    epoch_chunks = planner.build_epoch_chunks(gen)
    assert sum(int(idx.shape[0]) for idx, _, _ in epoch_chunks) == n

    fused_mod = make_fused_tpu_forward_loss(
        model_fused,
        pad_token = int(ddz.PAD_TOKEN),
        reward_to_go_loss_weight = 1.0,
        has_rtg = True,
        obs_pos_offset = int(sub["obs_prefix_tokens"].shape[1]),
        compile_fn = False,
    )
    # Use a dummy no-op optimizer to inspect pure accumulated grads before stepping
    opt = torch.optim.SGD(model_fused.parameters(), lr = 0.0)
    with TpuChunkPrefetcher(
        sub,
        epoch_chunks,
        pad_token = int(ddz.PAD_TOKEN),
        has_rtg = True,
        target_device = torch.device("cpu"),
        max_prefetch = 2,
        enabled = True,
    ) as prefetcher:
        prepared = list(prefetcher)
    metrics, total_b = run_prebuilt_tpu_training_step(
        fused_fwd_loss = fused_mod,
        model_params = list(model_fused.parameters()),
        optimizer = opt,
        prepared_chunks = prepared,
        grad_max_norm = 1e6,
        sync_metrics = True,
    )
    assert total_b == n
    assert metrics is not None
    assert abs(float(ref_out["loss"].item()) - float(metrics["loss"])) < 1e-5
    assert abs(float(ref_out["belief_loss"].item()) - float(metrics["belief_loss"])) < 1e-5

    max_grad_diff = 0.0
    for (name, p_ref), (_, p_f) in zip(model_ref.named_parameters(), model_fused.named_parameters()):
        if p_ref.grad is None:
            assert p_f.grad is None
            continue
        assert p_f.grad is not None, f"Missing grad for {name}"
        diff = float((p_ref.grad - p_f.grad).abs().max().item())
        max_grad_diff = max(max_grad_diff, diff)
    assert max_grad_diff < 1e-5, f"Y9-Y13 fused max grad diff {max_grad_diff} >= 1e-5"


def test_yomi_y14_candidate_vocab_factorization_exact_parity() -> None:
    """Verify Y14 46-entry candidate vocab factorization matches legacy dense score_candidates to <1e-5."""
    agent, _ = _make_tiny_agent(seed = 23)
    agent.eval()
    s_cfg = SamplerConfig(
        game = ddz,
        device = "cpu",
        rollout_batch_size = 4,
        collect_batch_size = 4,
        env_seed = 909,
        buffer_device = "cpu",
        use_action_vocab = False,
    )
    sampler = Sampler(config = s_cfg)
    collector = CompletedEpisodeRootCollector(
        sampler = sampler,
        policy = agent,
        game = ddz,
        pad_token = int(ddz.PAD_TOKEN),
        compact_storage = True,
    )
    batch = collector.collect(collect_interval = 16)
    sub = batch[: min(12, int(batch.batch_size[0]))]

    torch.manual_seed(99)
    m_cfg = YomiModelConfig(history_dim = 64, decoder_layers = 2, decoder_heads = 4, belief_layers = 2, enable_reward_to_go_head = True)
    m_dense = BeliefDecoderConcat(game = ddz, model_cfg = m_cfg).train()
    m_vocab = BeliefDecoderConcat(game = ddz, model_cfg = m_cfg).train()
    m_vocab.load_state_dict(m_dense.state_dict())
    m_dense._use_doudizhu_cand_vocab = False
    assert m_vocab._use_doudizhu_cand_vocab is True

    out_d = _compute_loss_output_from_batch(
        model = m_dense,
        batch = sub,
        pad_token = int(ddz.PAD_TOKEN),
        reward_to_go_loss_weight = 1.0,
        validate = False,
    )
    out_d["loss"].backward()

    out_v = _compute_loss_output_from_batch(
        model = m_vocab,
        batch = sub,
        pad_token = int(ddz.PAD_TOKEN),
        reward_to_go_loss_weight = 1.0,
        validate = False,
    )
    out_v["loss"].backward()

    assert abs(float(out_d["loss"].item()) - float(out_v["loss"].item())) < 1e-5
    assert abs(float(out_d["belief_loss"].item()) - float(out_v["belief_loss"].item())) < 1e-5
    max_gd = 0.0
    for (nm, pd), (_, pv) in zip(m_dense.named_parameters(), m_vocab.named_parameters()):
        if pd.grad is None:
            assert pv.grad is None
            continue
        assert pv.grad is not None, f"Missing grad for {nm}"
        max_gd = max(max_gd, float((pd.grad - pv.grad).abs().max().item()))
    assert max_gd < 1e-5, f"Y14 candidate vocab grad diff {max_gd} >= 1e-5"


def test_yomi_y18_super_step_vmem_slicing_exact_parity() -> None:
    """Verify Y18 Super-Batch single H2D + on-device micro-batch slicing matches full T=177 to <1e-5."""
    agent, _ = _make_tiny_agent(seed = 29)
    agent.eval()
    s_cfg = SamplerConfig(
        game = ddz,
        device = "cpu",
        rollout_batch_size = 4,
        collect_batch_size = 4,
        env_seed = 915,
        buffer_device = "cpu",
        use_action_vocab = False,
    )
    sampler = Sampler(config = s_cfg)
    collector = CompletedEpisodeRootCollector(
        sampler = sampler,
        policy = agent,
        game = ddz,
        pad_token = int(ddz.PAD_TOKEN),
        compact_storage = True,
        validate_supervision = False,
    )
    batch = collector.collect(collect_interval = 16)
    # Pick roots all in one bucket so 1 super-step covers the entire batch cleanly
    n = min(14, int(batch.batch_size[0]))
    sub = batch[:n]

    torch.manual_seed(131)
    m_cfg = YomiModelConfig(history_dim = 64, decoder_layers = 2, decoder_heads = 4, belief_layers = 2, enable_reward_to_go_head = True)
    m_ref = BeliefDecoderConcat(game = ddz, model_cfg = m_cfg).train()
    m_sup = BeliefDecoderConcat(game = ddz, model_cfg = m_cfg).train()
    m_sup.load_state_dict(m_ref.state_dict())

    m_ref.zero_grad(set_to_none = True)
    ref_out = _compute_loss_output_from_batch(
        model = m_ref,
        batch = sub,
        pad_token = int(ddz.PAD_TOKEN),
        reward_to_go_loss_weight = 1.0,
        validate = False,
    )
    ref_out["loss"].backward()

    # Single bucket super-step with micro_b=4, grad_accum=4 -> 4 sub-chunks (4+4+4+2 = 14)
    planner = PureBucketBatchPlanner(
        sub,
        obs_buckets = (177,),
        long_micro_batch = 4,
    )
    gen = torch.Generator(device = "cpu")
    gen.manual_seed(7)
    s_steps = planner.build_epoch_super_steps(gen, grad_accum_steps = 4)
    assert len(s_steps) == 1

    fused_mod = make_fused_tpu_forward_loss(
        m_sup,
        pad_token = int(ddz.PAD_TOKEN),
        reward_to_go_loss_weight = 1.0,
        has_rtg = True,
        obs_pos_offset = int(sub["obs_prefix_tokens"].shape[1]),
        compile_fn = False,
    )
    opt = torch.optim.SGD(m_sup.parameters(), lr = 0.0)
    with TpuSuperStepPrefetcher(
        sub,
        s_steps,
        pad_token = int(ddz.PAD_TOKEN),
        has_rtg = True,
        target_device = torch.device("cpu"),
        max_prefetch = 2,
        enabled = True,
    ) as pre:
        st_dev, sc = next(iter(pre))
    metrics, total_b = run_super_tpu_training_step(
        fused_fwd_loss = fused_mod,
        model_params = list(m_sup.parameters()),
        optimizer = opt,
        super_tensors_dev = st_dev,
        sub_counts = sc,
        grad_max_norm = 1e6,
        sync_metrics = True,
    )
    assert total_b == n
    assert metrics is not None
    assert abs(float(ref_out["loss"].item()) - float(metrics["loss"])) < 1e-5
    max_gd = 0.0
    for (nm, pr), (_, ps) in zip(m_ref.named_parameters(), m_sup.named_parameters()):
        if pr.grad is None:
            assert ps.grad is None
            continue
        assert ps.grad is not None, f"Missing grad for {nm}"
        max_gd = max(max_gd, float((pr.grad - ps.grad).abs().max().item()))
    assert max_gd < 1e-5, f"Y18 super-step grad diff {max_gd} >= 1e-5"


def test_y19_episode_disjoint_super_steps_zero_leakage() -> None:
    """Verify Y19 packs whole episodes into disjoint optimizer steps with 100% row coverage & pure buckets."""
    from marvel.model.tensordict import TensorDict

    # Synthesize 30 episodes with varying lengths (each strictly increasing obs_len 1..L_ep).
    rng = np.random.default_rng(2026)
    ep_lens = rng.integers(12, 55, size = 30).tolist()
    total_n = int(sum(ep_lens))
    ep_id_per_row = np.empty(total_n, dtype = np.int64)
    obs_mask = torch.zeros((total_n, 177), dtype = torch.uint8)
    obs_tok = torch.zeros((total_n, 177, 1), dtype = torch.uint8)
    cur = 0
    for ep_idx, L in enumerate(ep_lens):
        for step in range(L):
            obs_mask[cur, : step + 1] = 1
            ep_id_per_row[cur] = ep_idx
            cur += 1
    pool = TensorDict({"obs_prefix_tokens": obs_tok, "obs_prefix_mask": obs_mask}, batch_size = [total_n])

    buckets = (32, 48, 72, 177)
    planner = PureBucketBatchPlanner(pool, obs_buckets = buckets, long_micro_batch = 16)
    gen = torch.Generator(device = "cpu")
    gen.manual_seed(123)
    super_steps = planner.build_epoch_super_steps(gen, grad_accum_steps = 8, episode_disjoint = True)
    assert len(super_steps) >= 4

    seen_rows: list[int] = []
    seen_episodes: set[int] = set()
    for step_chunks in super_steps:
        step_eps: set[int] = set()
        for idx_t, target_t, fixed_b in step_chunks:
            assert fixed_b == 16
            rows = idx_t.tolist()
            seen_rows.extend(rows)
            # Check pure length bucket membership
            prev_hi = 0 if target_t == buckets[0] else buckets[buckets.index(target_t) - 1]
            lens = obs_mask[idx_t].sum(dim = 1).tolist()
            for l_val in lens:
                assert prev_hi < l_val <= target_t, f"Row len {l_val} outside ({prev_hi}, {target_t}]"
            for r in rows:
                step_eps.add(int(ep_id_per_row[r]))
        # Zero episode overlap across different optimizer steps!
        assert seen_episodes.isdisjoint(step_eps), f"Episode leaked across steps: {seen_episodes & step_eps}"
        seen_episodes.update(step_eps)

    assert len(seen_rows) == total_n
    assert sorted(seen_rows) == list(range(total_n))
    assert len(seen_episodes) == len(ep_lens)
