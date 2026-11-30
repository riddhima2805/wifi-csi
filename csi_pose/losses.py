import torch.nn.functional as F

BONES = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
]
PARENTS = [a for a, _ in BONES]
CHILDREN = [b for _, b in BONES]


def mpjpe(pred, gt):
    return (pred - gt).norm(dim=-1).mean()


def bone_lengths(p):
    return (p[..., PARENTS, :] - p[..., CHILDREN, :]).norm(dim=-1)


def pose_loss(pred, gt, bone_weight):
    l1 = F.l1_loss(pred, gt)
    bone = F.l1_loss(bone_lengths(pred), bone_lengths(gt))
    return l1 + bone_weight * bone, l1, bone
