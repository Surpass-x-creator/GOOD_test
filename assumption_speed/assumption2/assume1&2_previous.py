def forward(
    self,
    x: Tensor,
    x_action: Tensor,
    x_state: Tensor,
    c: Any,
    **kwargs: Any,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    Args:
        x: Input latent (or pixel) tensor for the primary stream.
        x_action: Action tensor associated with the batch.
        x_state: State tensor associated with the batch.
        c: Conditioning object (tensor/list/dict) consumed by `apply_model`.

    Returns:
        (loss, loss_dict) tuple.
    """

    t = torch.randint(0,
                      self.num_timesteps, (x.shape[0], ),
                        device=self.device).long()
    if self.use_dynamic_rescale:
        x = x * extract_into_tensor(self.scale_arr, t, x.shape)

    return self.p_losses(x, x_action, x_state, c, t, **kwargs)
