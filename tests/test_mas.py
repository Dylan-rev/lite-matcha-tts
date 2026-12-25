import itertools

import torch

from lite_matcha.models.alignment import maximum_path, maximum_path_numpy_only


def _bruteforce_mas(score: torch.Tensor) -> torch.Tensor:
    """Exact MAS for tiny [T_text, T_mel] problems."""
    t_x, t_y = score.shape
    best = None
    best_path = None
    # Non-decreasing assignment of each mel frame to a text index, covering all text tokens.
    for cuts in itertools.combinations(range(1, t_y), t_x - 1):
        bounds = (0,) + cuts + (t_y,)
        path = torch.zeros(t_x, t_y)
        total = 0.0
        for x in range(t_x):
            path[x, bounds[x] : bounds[x + 1]] = 1
            total += float(score[x, bounds[x] : bounds[x + 1]].sum())
        if best is None or total > best:
            best = total
            best_path = path
    return best_path


def _assert_valid_alignment(path: torch.Tensor, t_x: int, t_y: int):
    assert path.shape == (t_x, t_y)
    assert torch.allclose(path.sum(dim=0), torch.ones(t_y))
    assert torch.all(path.sum(dim=1) >= 1)
    assigned = path.argmax(dim=0)
    assert torch.all(assigned[1:] >= assigned[:-1])


def test_mas_matches_bruteforce_and_is_monotonic():
    torch.manual_seed(0)
    t_x, t_y = 3, 6
    score = torch.randn(1, t_x, t_y)
    mask = torch.ones(1, t_x, t_y)
    path = maximum_path(score, mask)[0]
    path_np = maximum_path_numpy_only(score, mask)[0]
    _assert_valid_alignment(path, t_x, t_y)
    assert torch.equal(path, path_np)
    brute = _bruteforce_mas(score[0])
    # Scores of the recovered paths should match the optimum.
    assert torch.allclose((path * score[0]).sum(), (brute * score[0]).sum(), atol=1e-5)


def test_mas_respects_padding_mask():
    score = torch.zeros(2, 4, 7)
    mask = torch.zeros(2, 4, 7)
    mask[0, :3, :5] = 1
    mask[1, :4, :7] = 1
    path = maximum_path(score, mask)
    assert path[0, 3].sum() == 0
    assert path[0, :, 5:].sum() == 0
    _assert_valid_alignment(path[0, :3, :5], 3, 5)
    _assert_valid_alignment(path[1], 4, 7)
