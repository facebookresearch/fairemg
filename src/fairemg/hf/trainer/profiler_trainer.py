# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# 
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# 

import logging
import math
import os
import shutil
import sys
import time
from typing import Any

import torch
from torch import distributed as dist
from torch import nn
from transformers.trainer import (
    TRAINER_STATE_NAME,
    DebugOption,
    DebugUnderflowOverflow,
    ParallelMode,
    TrainerState,
    TrainOutput,
    get_model_param_count,
    is_apex_available,
    speed_metrics,
)

from fairemg.data.samplers.distributed_sampler import DistributedSampler
from fairemg.hf.trainer.base_hf_trainer import Trainer
from fairemg.utils.dist import is_main_process
from fairemg.utils.profile import (
    ModelStepMetric,
    ProfilerMetrics,
    log_memory_usage_to_file,
)

if is_apex_available():
    from apex import amp

from pathlib import Path

from torch.profiler import profile, record_function

from fairemg.hf.model.utils import ModelOutput

logger = logging.getLogger(__name__)


class ProfilerTrainer(Trainer):
    # Override the Trainer to add support for profiling.

    # copy-pasted from https://github.com/huggingface/transformers/blob/v4.36.2/src/transformers/trainer.py#L1562
    def _inner_training_loop(
        self,
        batch_size=None,
        args=None,
        resume_from_checkpoint=None,
        ignore_keys_for_eval=None,
    ):
        self.accelerator.free_memory()
        self._train_batch_size = batch_size
        if self.args.auto_find_batch_size:
            self.state.train_batch_size = self._train_batch_size
        logger.debug(
            f"Currently training with a batch size of: {self._train_batch_size}"
        )
        # Data loader and number of training steps
        train_dataloader = self.get_train_dataloader()

        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number of training steps per epoch: num_update_steps_per_epoch
        # total number of training steps to execute: max_steps
        total_train_batch_size = (
            self._train_batch_size * args.gradient_accumulation_steps * args.world_size
        )

        num_train_tokens = None
        len_dataloader = len(train_dataloader)
        num_update_steps_per_epoch = len_dataloader // args.gradient_accumulation_steps
        num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
        num_examples = self.num_examples(train_dataloader)
        if args.max_steps > 0:
            max_steps = args.max_steps
            num_train_epochs = args.max_steps // num_update_steps_per_epoch + int(
                args.max_steps % num_update_steps_per_epoch > 0
            )
            # May be slightly incorrect if the last batch in the training dataloader has a smaller size but it's
            # the best we can do.
            num_train_samples = args.max_steps * total_train_batch_size
            if args.include_tokens_per_second:
                num_train_tokens = (
                    self.num_tokens(train_dataloader, args.max_steps)
                    * args.gradient_accumulation_steps
                )
        else:
            max_steps = math.ceil(args.num_train_epochs * num_update_steps_per_epoch)
            num_train_epochs = math.ceil(args.num_train_epochs)
            num_train_samples = (
                self.num_examples(train_dataloader) * args.num_train_epochs
            )
            if args.include_tokens_per_second:
                num_train_tokens = (
                    self.num_tokens(train_dataloader) * args.num_train_epochs
                )

        if DebugOption.UNDERFLOW_OVERFLOW in self.args.debug:
            if self.args.n_gpu > 1:
                # nn.DataParallel(model) replicates the model, creating new variables and module
                # references registered here no longer work on other gpus, breaking the module
                raise ValueError(
                    "Currently --debug underflow_overflow is not supported under DP. Please use DDP"
                    " (torchrun or torch.distributed.launch (deprecated))."
                )
            else:
                debug_overflow = DebugUnderflowOverflow(self.model)  # noqa

        delay_optimizer_creation = self.is_fsdp_enabled

        # We need to reset the scheduler, as its parameters may be different on subsequent calls
        if self._created_lr_scheduler:
            self.lr_scheduler = None
            self._created_lr_scheduler = False

        if not delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        self.state = TrainerState()
        self.state.train_batch_size = self._train_batch_size

        # Compute absolute values for logging, eval, and save if given as ratio
        if args.logging_steps is not None:
            if args.logging_steps < 1:
                self.state.logging_steps = math.ceil(max_steps * args.logging_steps)
            else:
                self.state.logging_steps = args.logging_steps
        if args.eval_steps is not None:
            if args.eval_steps < 1:
                self.state.eval_steps = math.ceil(max_steps * args.eval_steps)
            else:
                self.state.eval_steps = args.eval_steps
        if args.save_steps is not None:
            if args.save_steps < 1:
                self.state.save_steps = math.ceil(max_steps * args.save_steps)
            else:
                self.state.save_steps = args.save_steps

        model = self._wrap_model(self.model_wrapped)

        # as the model is wrapped, don't use `accelerator.prepare`
        # this is for unhandled cases such as
        # DataParallel, IPEX
        use_accelerator_prepare = True if model is self.model else False

        if delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        # prepare using `accelerator` prepare
        if use_accelerator_prepare:

            self.model.train()
            if hasattr(self.lr_scheduler, "step"):
                if self.use_apex:
                    model = self.accelerator.prepare(self.model)
                else:
                    model, self.optimizer = self.accelerator.prepare(
                        self.model, self.optimizer
                    )
            else:
                # to handle cases wherein we pass "DummyScheduler" such as when it is specified in DeepSpeed config.
                model, self.optimizer, self.lr_scheduler = self.accelerator.prepare(
                    self.model, self.optimizer, self.lr_scheduler
                )

        if self.is_fsdp_enabled:
            self.model = self.model_wrapped = model

        # for the rest of this function `model` is the outside model, whether it was wrapped or not
        if model is not self.model:
            self.model_wrapped = model

        if resume_from_checkpoint is not None:
            raise RuntimeError(
                f"Do not resume from a checkpoint when profiling the model. `resume_from_checkpoint` is set to {resume_from_checkpoint}"
            )
        if resume_from_checkpoint is not None:
            if self.is_fsdp_enabled:
                self._load_from_checkpoint(resume_from_checkpoint, self.model_wrapped)

        # Check if saved optimizer or scheduler states exist
        self._load_optimizer_and_scheduler(resume_from_checkpoint)

        # important: at this point:
        # self.model         is the Transformers Model
        # self.model_wrapped is DDP(Transformers Model), Deepspeed(Transformers Model),
        # FSDP(Transformers Model), Dynamo Optimized Module(Transformers Model) etc.

        # Train!
        if is_main_process():
            logger.info("***** Running training *****")
            logger.info(f"  Num examples = {num_examples:,}")
            logger.info(f"  Num Epochs = {num_train_epochs:,}")
            logger.info(
                f"  Instantaneous batch size per device = {self.args.per_device_train_batch_size:,}"
            )
            if self.args.per_device_train_batch_size != self._train_batch_size:
                logger.info(
                    f"  Training with DataParallel so batch size has been adjusted to: {self._train_batch_size:,}"
                )
            logger.info(
                f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size:,}"
            )
            logger.info(
                f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}"
            )
            logger.info(f"  Total optimization steps = {max_steps:,}")
            logger.info(
                f"  Number of trainable parameters = {get_model_param_count(model, trainable_only=True):,}"
            )

        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        steps_trained_progress_bar = None

        # Check if continuing training from a checkpoint
        if resume_from_checkpoint is not None and os.path.isfile(
            os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME)
        ):
            self.state = TrainerState.load_from_json(
                os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME)
            )
            epochs_trained = self.state.global_step // num_update_steps_per_epoch
            if not args.ignore_data_skip:
                steps_trained_in_current_epoch = self.state.global_step % (
                    num_update_steps_per_epoch
                )
                steps_trained_in_current_epoch *= args.gradient_accumulation_steps
            else:
                steps_trained_in_current_epoch = 0

            if is_main_process():
                logger.info(
                    "  Continuing training from checkpoint, will skip to saved global_step"
                )
                logger.info(f"  Continuing training from epoch {epochs_trained}")
                logger.info(
                    f"  Continuing training from global step {self.state.global_step}"
                )
            if not args.ignore_data_skip:
                if is_main_process():
                    logger.info(
                        f"  Will skip the first {epochs_trained} epochs then the first"
                        f" {steps_trained_in_current_epoch} batches in the first epoch."
                    )

        # Update the references
        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader
        # This should be the same if the state has been saved but in case the training arguments changed, it's safer
        # to set this after the load.
        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        # tr_loss is a tensor to avoid synchronization of TPUs through .item()
        tr_loss = torch.tensor(0.0).to(args.device)
        tr_loss_components: dict[str, torch.Tensor] = {}
        # _total_loss_scalar is updated everytime .item() has to be called on tr_loss and stores the sum of all losses
        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        model.zero_grad()

        self.control = self.callback_handler.on_train_begin(
            args, self.state, self.control
        )

        # Skip the first epochs_trained epochs to get the random state of the dataloader at the right point.
        if not args.ignore_data_skip:
            for epoch in range(epochs_trained):
                # We just need to begin an iteration to create the randomization of the sampler.
                for _ in train_dataloader:
                    break

        total_batched_samples = 0
        for epoch in range(epochs_trained, num_train_epochs):
            epoch_iterator = train_dataloader
            if hasattr(epoch_iterator, "set_epoch"):
                epoch_iterator.set_epoch(epoch)

            steps_in_epoch = (
                len(epoch_iterator)
                if len_dataloader is not None
                else args.max_steps * args.gradient_accumulation_steps
            )
            self.control = self.callback_handler.on_epoch_begin(
                args, self.state, self.control
            )

            if (
                epoch == epochs_trained
                and resume_from_checkpoint is not None
                and steps_trained_in_current_epoch == 0
            ):
                self._load_rng_state(resume_from_checkpoint)

            rng_to_sync = False
            steps_skipped = 0
            if steps_trained_in_current_epoch > 0:
                assert isinstance(epoch_iterator.sampler, DistributedSampler)
                epoch_iterator.sampler.batches_to_skip = steps_trained_in_current_epoch
                steps_skipped = steps_trained_in_current_epoch
                steps_trained_in_current_epoch = 0
                rng_to_sync = True

            step = -1

            # Assigning default values to these variables so that the
            # code does not break in special case where we re-start
            # training for a model that has already finished all training
            # steps. In such a case, the model wont take any steps and
            # so these two variables will not be defined.
            grad_norm_before_clipping: torch.Tensor = torch.Tensor([-1])
            # grad_norm_after_clipping: torch.Tensor = torch.Tensor([-1])

            tr_loss = self._run_one_epoch(
                steps_trained_progress_bar=steps_trained_progress_bar,
                steps_in_epoch=steps_in_epoch,
                steps_skipped=steps_skipped,
                rng_to_sync=rng_to_sync,
                epoch_iterator=epoch_iterator,
                total_batched_samples=total_batched_samples,
                resume_from_checkpoint=resume_from_checkpoint,
                steps_trained_in_current_epoch=steps_trained_in_current_epoch,
                args=args,
                model=model,
                epoch=epoch,
                tr_loss=tr_loss,
            )

            if step < 0:
                logger.warning(
                    "There seems to be not a single sample in your epoch_iterator, stopping training at step"
                    f" {self.state.global_step}! This is expected if you're using an IterableDataset and set"
                    f" num_steps ({max_steps}) higher than the number of available samples."
                )
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(
                args, self.state, self.control
            )
            self._maybe_log_save_evaluate(
                tr_loss,
                tr_loss_components,
                model,
                epoch,
                ignore_keys_for_eval,
                grad_norm_before_clipping,
            )

            if self.control.should_training_stop:
                break

        if is_main_process():
            logger.info(
                "\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n"
            )
        if args.load_best_model_at_end and self.state.best_model_checkpoint is not None:
            # Wait for everyone to get here so we are sure the model has been saved by process 0.
            if args.parallel_mode == ParallelMode.DISTRIBUTED:
                dist.barrier()

            self._load_best_model()

        # add remaining tr_loss
        self._total_loss_scalar += tr_loss.item()
        train_loss = self._total_loss_scalar / self.state.global_step

        metrics = speed_metrics(
            "train",
            start_time,
            num_samples=num_train_samples,
            num_steps=self.state.max_steps,
            num_tokens=num_train_tokens,
        )
        self.store_flos()
        metrics["total_flos"] = self.state.total_flos
        metrics["train_loss"] = train_loss

        self.is_in_train = False

        self._memory_tracker.stop_and_update_metrics(metrics)

        self.log(metrics)

        run_dir = self._get_output_dir()
        checkpoints_sorted = self._sorted_checkpoints(
            use_mtime=False, output_dir=run_dir
        )

        # Delete the last checkpoint when save_total_limit=1 if it's different from the best checkpoint and process allowed to save.
        if (
            self.args.should_save
            and self.state.best_model_checkpoint is not None
            and self.args.save_total_limit == 1
        ):
            for checkpoint in checkpoints_sorted:
                if not os.path.samefile(checkpoint, self.state.best_model_checkpoint):
                    if is_main_process():
                        logger.info(
                            f"Deleting older checkpoint [{checkpoint}] due to args.save_total_limit"
                        )
                    shutil.rmtree(checkpoint)

        self.control = self.callback_handler.on_train_end(
            args, self.state, self.control
        )

        return TrainOutput(self.state.global_step, train_loss, metrics)

    def _run_one_epoch(
        self,
        steps_trained_progress_bar,
        steps_in_epoch: int,
        steps_skipped: int,
        rng_to_sync,
        epoch_iterator,
        total_batched_samples: int,
        resume_from_checkpoint: bool,
        steps_trained_in_current_epoch: int,
        args,
        model,
        epoch: int,
        tr_loss,
    ):
        output_dir = self.profiler_config.output_dir
        if is_main_process():
            Path(output_dir).mkdir(exist_ok=True)
            logger.info("Started Profiling")
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()

        for step, inputs in enumerate(epoch_iterator):
            break
            # we will use the first input for all the profiling. This should hide all the IO overhead.
        end_event.record()
        torch.cuda.synchronize()
        time_to_load_first_batch_in_ms = start_event.elapsed_time(end_event)
        elapsed = time_to_load_first_batch_in_ms / 1000.0
        if is_main_process():
            logger.info(f"Took {elapsed=} seconds to load the first batch of data")
            logger.info("***** Starting Warmup *****\n")

        num_warmup_steps = self.profiler_config.num_warmup_steps
        for step in range(num_warmup_steps):
            # Run warmup for `num_warmup_steps` steps.
            self._run_one_forward_step(
                steps_trained_progress_bar=steps_trained_progress_bar,
                steps_in_epoch=steps_in_epoch,
                steps_skipped=steps_skipped,
                rng_to_sync=rng_to_sync,
                inputs=inputs,
                total_batched_samples=total_batched_samples,
                resume_from_checkpoint=resume_from_checkpoint,
                steps_trained_in_current_epoch=steps_trained_in_current_epoch,
                args=args,
                model=model,
                epoch=epoch,
                tr_loss=tr_loss,
                step=step,
                should_log_memory_usage=False,
            )
        if is_main_process():
            logger.info("***** Warmup Done *****\n")
            logger.info("***** Starting to track memory usage *****\n")
        num_steps_to_track_memory = self.profiler_config.num_steps_to_track_memory
        for step in range(num_steps_to_track_memory):
            if is_main_process():
                logger.info(f"Starting to track memory usage for the step {step}:")
            self._run_one_forward_step(
                steps_trained_progress_bar=steps_trained_progress_bar,
                steps_in_epoch=steps_in_epoch,
                steps_skipped=steps_skipped,
                rng_to_sync=rng_to_sync,
                inputs=inputs,
                total_batched_samples=total_batched_samples,
                resume_from_checkpoint=resume_from_checkpoint,
                steps_trained_in_current_epoch=steps_trained_in_current_epoch,
                args=args,
                model=model,
                epoch=epoch,
                tr_loss=tr_loss,
                step=step,
                should_log_memory_usage=True,
            )
            if is_main_process():
                logger.info(f"Finished tracking memory usage for the step: {step}\n")

        if is_main_process():
            logger.info("***** Finished tracking memory usage *****\n")
            logger.info("***** Started tracking time *****\n")

        run_times = []

        num_steps_to_time_model = self.profiler_config.num_steps_to_time_model
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for step in range(num_steps_to_time_model):
            self._run_one_forward_step(
                steps_trained_progress_bar=steps_trained_progress_bar,
                steps_in_epoch=steps_in_epoch,
                steps_skipped=steps_skipped,
                rng_to_sync=rng_to_sync,
                inputs=inputs,
                total_batched_samples=total_batched_samples,
                resume_from_checkpoint=resume_from_checkpoint,
                steps_trained_in_current_epoch=steps_trained_in_current_epoch,
                args=args,
                model=model,
                epoch=epoch,
                tr_loss=tr_loss,
                step=step,
                should_log_memory_usage=False,
            )
        end_event.record()
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed = elapsed_time_ms / 1000.0
        run_times.append(elapsed)
        if is_main_process():
            logger.info(
                f"Time for {num_steps_to_time_model} steps, for {epoch}th epoch: {elapsed}seconds"
            )
            logger.info("***** Finished tracking time *****")
            model_step_metric = ModelStepMetric(
                time_to_do_model_steps_in_ms=elapsed_time_ms,
                num_steps_to_time_model=num_steps_to_time_model,
            )
            profiler_metrics = ProfilerMetrics(
                time_to_load_first_batch_in_ms=time_to_load_first_batch_in_ms,
                model_step_metric=model_step_metric,
            )
            profiler_metrics.log_to_file(file_to_write_to=self.profiler_config.log_file)

        num_steps_to_profile_model = self.profiler_config.num_steps_to_profile_model
        if num_steps_to_profile_model:
            torch.cuda.synchronize()

            with profile(
                with_stack=True,
                with_flops=False,
                profile_memory=True,
                record_shapes=False,
                on_trace_ready=torch.profiler.tensorboard_trace_handler(output_dir),
            ) as prof:
                for i in range(num_steps_to_profile_model):
                    with record_function(f"run_{i}th_forward_step"):
                        self._run_one_forward_step(
                            steps_trained_progress_bar=steps_trained_progress_bar,
                            steps_in_epoch=steps_in_epoch,
                            steps_skipped=steps_skipped,
                            rng_to_sync=rng_to_sync,
                            inputs=inputs,
                            total_batched_samples=total_batched_samples,
                            resume_from_checkpoint=resume_from_checkpoint,
                            steps_trained_in_current_epoch=steps_trained_in_current_epoch,
                            args=args,
                            model=model,
                            epoch=epoch,
                            tr_loss=tr_loss,
                            step=step,
                            should_log_memory_usage=False,
                        )

            if is_main_process():
                print(
                    prof.key_averages(group_by_stack_n=5).table(
                        sort_by="self_cuda_time_total", row_limit=2
                    )
                )
                logger.info("***** Finished profiling *****\n")

        sys.exit(0)

    def _run_one_forward_step(
        self,
        steps_trained_progress_bar,
        steps_in_epoch: int,
        steps_skipped: int,
        rng_to_sync,
        inputs: torch.Tensor,
        total_batched_samples: int,
        resume_from_checkpoint: bool,
        steps_trained_in_current_epoch: int,
        args,
        model,
        epoch: int,
        tr_loss,
        step: int,
        should_log_memory_usage: bool,
    ):

        if should_log_memory_usage:
            log_memory_usage_to_file(
                file_to_write_to=self.profiler_config.log_file,
                prefix="At start of run_one_forward_step",
            )
        if self.args.include_num_input_tokens_seen:
            main_input_name = getattr(self.model, "main_input_name", "input_ids")
            if main_input_name not in inputs:
                logger.warning(
                    "Tried to track the number of tokens seen, however the current model is "
                    "not configured properly to know what item is the input. To fix this, add "
                    "a `main_input_name` attribute to the model class you are using."
                )
            else:
                self.state.num_input_tokens_seen += self.accelerator.gather(
                    inputs[main_input_name]
                ).numel()
        if rng_to_sync:
            self._load_rng_state(resume_from_checkpoint)
            rng_to_sync = False

        # Skip past any already trained steps if resuming training
        if steps_trained_in_current_epoch > 0:
            steps_trained_in_current_epoch -= 1
            if steps_trained_progress_bar is not None:
                steps_trained_progress_bar.update(1)
            if steps_trained_in_current_epoch == 0:
                self._load_rng_state(resume_from_checkpoint)
            # continue
        elif steps_trained_progress_bar is not None:
            steps_trained_progress_bar.close()
            steps_trained_progress_bar = None

        if step % args.gradient_accumulation_steps == 0:
            self.control = self.callback_handler.on_step_begin(
                args, self.state, self.control
            )

        with self.accelerator.accumulate(model):
            if should_log_memory_usage:
                log_memory_usage_to_file(
                    file_to_write_to=self.profiler_config.log_file,
                    prefix="Before start of training_step",
                )
            outputs = self.training_step(
                model, inputs, should_log_memory_usage=should_log_memory_usage
            )
            if should_log_memory_usage:
                log_memory_usage_to_file(
                    file_to_write_to=self.profiler_config.log_file,
                    prefix="After start of training_step",
                )

        tr_loss += outputs.total_loss

        # commenting this out as this function is not implemented by the model
        # so it just returns 0 for now
        # self.current_flos += float(self.floating_point_ops(inputs))

        is_last_step_and_steps_less_than_grad_acc = (
            steps_in_epoch <= args.gradient_accumulation_steps
            and (step + 1) == steps_in_epoch
        )

        if (
            total_batched_samples % args.gradient_accumulation_steps == 0
            or
            # last step in epoch but step is always smaller than gradient_accumulation_steps
            is_last_step_and_steps_less_than_grad_acc
        ):
            # the `or` condition of `is_last_step_and_steps_less_than_grad_acc` is not covered
            # in accelerate. So, explicitly enable sync gradients to True in that case.
            if is_last_step_and_steps_less_than_grad_acc:
                self.accelerator.gradient_state._set_sync_gradients(True)

            # Gradient clipping
            if args.max_grad_norm is not None and args.max_grad_norm > 0:
                if self.use_apex:
                    # Revert to normal clipping otherwise, handling Apex or full precision
                    grad_norm_before_clipping = nn.utils.clip_grad_norm_(
                        amp.master_params(self.optimizer),
                        args.max_grad_norm,
                    )
                else:
                    grad_norm_before_clipping = self.accelerator.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )

            if grad_norm_before_clipping is None:
                raise NotImplementedError(f"Compute grad norm first")

            # Optimizer step
            if should_log_memory_usage:
                log_memory_usage_to_file(
                    file_to_write_to=self.profiler_config.log_file,
                    prefix="Before start of optimizer step",
                )
            self.optimizer.step()
            if should_log_memory_usage:
                log_memory_usage_to_file(
                    file_to_write_to=self.profiler_config.log_file,
                    prefix="After start of optimizer step",
                )
            optimizer_was_run = not self.accelerator.optimizer_step_was_skipped
            if optimizer_was_run:
                # Delay optimizer scheduling until metrics are generated
                if not isinstance(
                    self.lr_scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.lr_scheduler.step()
            if should_log_memory_usage:
                log_memory_usage_to_file(
                    file_to_write_to=self.profiler_config.log_file,
                    prefix="Before `model.zero_grad()`",
                )
            model.zero_grad()
            if should_log_memory_usage:
                log_memory_usage_to_file(
                    file_to_write_to=self.profiler_config.log_file,
                    prefix="After `model.zero_grad()`",
                )
            self.state.global_step += 1
            self.state.epoch = epoch + (step + 1 + steps_skipped) / steps_in_epoch
            self.control = self.callback_handler.on_step_end(
                args, self.state, self.control
            )

        else:
            self.control = self.callback_handler.on_substep_end(
                args, self.state, self.control
            )

        if should_log_memory_usage:
            log_memory_usage_to_file(
                file_to_write_to=self.profiler_config.log_file,
                prefix="At end of run_one_forward_step",
            )

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        should_log_memory_usage: bool,
    ) -> ModelOutput:
        """
        Perform a training step on a batch of inputs.

        Subclass and override to inject custom behavior.

        Args:
            model (`nn.Module`):
                The model to train.
            inputs (`Dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.

                The dictionary will be unpacked before being fed to the model. Most models expect the targets under the
                argument `labels`. Check your model's documentation for all accepted arguments.

        Return:
            `torch.Tensor`: The tensor with training loss on this batch.
        """
        model.train()
        inputs = self._prepare_inputs(inputs)

        with self.compute_loss_context_manager():
            if should_log_memory_usage:
                log_memory_usage_to_file(
                    file_to_write_to=self.profiler_config.log_file,
                    prefix="Before start of `self.compute_loss`",
                )
            outputs = model(**inputs)
            total_loss = outputs.total_loss
            if should_log_memory_usage:
                log_memory_usage_to_file(
                    file_to_write_to=self.profiler_config.log_file,
                    prefix="After end of `self.compute_loss`",
                )

        if self.args.n_gpu > 1:
            total_loss = (
                total_loss.mean()
            )  # mean() to average on multi-gpu parallel training

        if should_log_memory_usage:
            log_memory_usage_to_file(
                file_to_write_to=self.profiler_config.log_file,
                prefix="Before start of loss.backward",
            )
        if self.use_apex:
            with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            self.accelerator.backward(total_loss)
        if should_log_memory_usage:
            log_memory_usage_to_file(
                file_to_write_to=self.profiler_config.log_file,
                prefix="After end of loss.backward",
            )

        for loss_name in outputs.loss:
            outputs.loss[loss_name] = (
                outputs.loss[loss_name].detach() / self.args.gradient_accumulation_steps
            )
        return outputs
