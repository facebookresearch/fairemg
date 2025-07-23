# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from transformers import TrainingArguments as BaseHFTrainingArguments

from fairemg.config.dataloader import DataloaderConfig
from fairemg.config.logger import LoggerConfig
from fairemg.config.optimizer import OptimizerConfig
from fairemg.config.trainer import TrainerConfig


@dataclass
class HFTrainingArguments(BaseHFTrainingArguments):
    """
    HFTrainingArguments is a modified version of the transformers
    library TrainingArguments that disables interactions with the
    Hugging Face Hub.

    Args:
        eval_dataloader_num_workers (`int`, *optional*):
            Number of workers to use for data loading during eval.
    """

    eval_dataloader_num_workers: int = field(
        default=8,
        metadata={
            "help": """
                  Number of workers to use for data loading during eval.
                """
        },
    )

    train_dataloader_prefetch_factor: int = field(
        default=10,
        metadata={
            "help": """
                  Prefetch factor for each dataloading worker during training.
                """
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self._disable_interactions_with_hub()

    def _disable_interactions_with_hub(self):
        if self.push_to_hub:
            raise RuntimeError(
                "`self.push_to_hub` and `self.hub_always_push` must be `False`."
            )
        self.hub_strategy = None

    def set_push_to_hub(self, **kwargs):
        raise NotImplementedError


def build(
    logger: LoggerConfig,
    dataloader: DataloaderConfig,
    trainer: TrainerConfig,
    optimizer: OptimizerConfig,
) -> HFTrainingArguments:
    if trainer.should_use_fsdp:
        fsdp_kwargs = {
            "fsdp": "no_shard auto_wrap",
            "fsdp_config": {
                "auto_wrap_policy": "SIZE_BASED_WRAP",
                "min_num_params": int(1e8),
                "backward_prefetch_policy": "BACKWARD_PRE",
                "cpu_ram_efficient_loading": "true",
                "forward_prefetch": "false",
                "offload_params": "false",
                "sharding_strategy": "no_shard",
                "state_dict_type": "FULL_STATE_DICT",
                "sync_module_states": "true",
                "use_orig_params": "true",
            },
        }
    else:
        fsdp_kwargs = {}
    hf_training_arguments = HFTrainingArguments(
        dataloader_num_workers=dataloader.num_workers,
        train_dataloader_prefetch_factor=dataloader.prefetch_factor,
        eval_dataloader_num_workers=dataloader.eval_num_workers,
        dataloader_drop_last=dataloader.drop_last,
        per_device_train_batch_size=dataloader.per_device_train_batch_size,
        per_device_eval_batch_size=dataloader.per_device_eval_batch_size,
        output_dir=logger.output_dir,
        logging_steps=logger.logging_steps,
        logging_nan_inf_filter=False,
        learning_rate=optimizer.learning_rate,
        weight_decay=optimizer.weight_decay,
        lr_scheduler_type=optimizer.learning_rate_scheduler,
        warmup_ratio=optimizer.warmup_ratio,
        warmup_steps=optimizer.warmup_steps,
        max_grad_norm=optimizer.max_grad_norm,
        gradient_accumulation_steps=trainer.gradient_accumulation_steps,
        num_train_epochs=trainer.num_train_epochs,
        max_steps=trainer.max_steps,
        evaluation_strategy=trainer.evaluation_strategy,
        eval_steps=trainer.eval_steps,
        save_strategy=trainer.save_strategy,
        save_steps=trainer.save_steps,
        save_total_limit=trainer.save_total_limit,
        load_best_model_at_end=trainer.load_best_model_at_end,
        metric_for_best_model=trainer.metric_for_best_model,
        greater_is_better=trainer.greater_is_better,
        ddp_find_unused_parameters=trainer.ddp_find_unused_parameters,
        fp16=False,
        bf16=trainer.should_use_bf16,
        tf32=trainer.should_use_tf32,
        label_names=trainer.label_names,
        label_smoothing_factor=0.0,
        past_index=-1,
        ddp_backend="nccl",
        do_train=True,
        dispatch_batches=False,
        # If dispatch_batches is set to True, all the batches (across
        # all the gpus) need to be set to the same size. This is (i) currently
        # not supported and (ii) could be inefficient in practice.
        # This argument is newly exposed in transformers library. Enabling
        # as this should speed up dataloading.
        dataloader_persistent_workers=False,
        # The following 2 arguments are newly introduced. Disabling them
        # explicitly, even though they are disabled by default, as we do
        # not want to use them.
        include_tokens_per_second=False,
        include_num_input_tokens_seen=False,
        # Switching to safetensors. While this anyways the default choice
        # in the new version, making it explicit since all the experiments
        # in H2 2023 did not use safetensors.
        save_safetensors=True,
        # The default value for the following argument is updated to `all`
        # now. So overriding it to the previous value of `none`.
        report_to="none",
        **fsdp_kwargs,
        deepspeed=None,
    )
    return hf_training_arguments
