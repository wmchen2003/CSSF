import torch


@torch.no_grad()
def update_ema(student, teacher, decay):
    for s, t in zip(student.parameters(), teacher.parameters()):
        t.mul_(decay).add_(s, alpha=1.-decay)
    # BatchNorm statistics are copied, not updated by a teacher forward pass.
    for s, t in zip(student.buffers(), teacher.buffers()):
        t.copy_(s)
