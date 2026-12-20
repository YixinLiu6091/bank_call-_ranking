import pytest
import torch

from bankcall.models import MLP, FTTransformer

CARDS = [5, 3, 4]


def _batch(n=16, n_num=4, cards=CARDS):
    torch.manual_seed(0)
    x_num = torch.randn(n, n_num)
    x_cat = torch.stack([torch.randint(0, c, (n,)) for c in cards], dim=1) if cards else torch.zeros(n, 0, dtype=torch.long)
    return x_num, x_cat


@pytest.mark.parametrize("model", [MLP(4, CARDS, emb_dim=8), FTTransformer(4, CARDS, d_token=16, n_blocks=2)])
def test_output_is_one_logit_per_row(model):
    x_num, x_cat = _batch()
    out = model(x_num, x_cat)
    assert out.shape == (16,) and torch.isfinite(out).all()


@pytest.mark.parametrize("model", [MLP(4, CARDS), FTTransformer(4, CARDS, d_token=16)])
def test_every_parameter_receives_a_gradient(model):
    x_num, x_cat = _batch()
    model(x_num, x_cat).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@pytest.mark.parametrize("cls", [MLP, FTTransformer])
def test_numeric_only_input_works(cls):
    model = cls(5, []) if cls is MLP else cls(5, [], d_token=16)
    x_num, x_cat = _batch(n_num=5, cards=[])
    assert model(x_num, x_cat).shape == (16,)


def test_rare_bucket_code_zero_is_a_valid_input():
    model = FTTransformer(4, CARDS, d_token=16)
    x_num, x_cat = _batch()
    x_cat[:] = 0
    assert torch.isfinite(model(x_num, x_cat)).all()


def test_ft_tokenizer_uses_separate_rows_per_column():
    model = FTTransformer(2, [3, 3], d_token=8)
    # code 1 of column 0 and code 1 of column 1 must map to different embedding rows
    assert model.tokenizer.cat_offsets.tolist() == [0, 3]


def test_invalid_configurations_raise():
    with pytest.raises(ValueError):
        FTTransformer(4, CARDS, d_token=30, n_heads=4)
    with pytest.raises(ValueError):
        MLP(0, [])


def test_eval_mode_is_deterministic():
    model = FTTransformer(4, CARDS, d_token=16).eval()
    x_num, x_cat = _batch()
    assert torch.equal(model(x_num, x_cat), model(x_num, x_cat))
