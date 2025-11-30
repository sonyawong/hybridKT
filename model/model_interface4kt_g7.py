import inspect
import torch
import importlib
from torch import nn
from torch.nn import functional as F
import torch.optim.lr_scheduler as lrs
import pytorch_lightning as pl
from transformers import AutoModelForCausalLM, AutoTokenizer
import random
from pandas.core.frame import DataFrame
import os.path as op
import os
from optims import LinearWarmupCosineLRScheduler
import numpy as np
from .qdkt import QDKT
from .qikt import QIKT
from peft import (
    get_peft_config,
    get_peft_model,
    get_peft_model_state_dict,
    LoraConfig,
    TaskType,
    PeftModel,
)
import json
import copy
import pandas as pd
from sklearn.metrics import roc_auc_score
import numpy as np
import logging

# log_path = "./logs/llakt_debug.log"

# logging.basicConfig(
#     filename=log_path,  # 指定日志文件名
#     filemode="a",  # 追加模式，可以是'a'或'w'，默认为'a'
#     format="%(asctime)s [%(levelname)s] [%(funcName)s]: %(message)s",
#     datefmt="%Y-%m-%d %H:%M:%S",
#     level=logging.INFO,
# )


class MInterface4KT4G7(pl.LightningModule):
    def __init__(self, **kargs):
        super().__init__()
        self.save_hyperparameters()
        self.rec_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )  # 新增设备记
        self.load_llm(self.hparams.llm_path)
        self.load_rec_model(self.hparams.rec_model_path)
        self.load_projector()

    def forward(self, batch):
        targets = batch["tokens"].input_ids.masked_fill(
            batch["tokens"].input_ids == self.llama_tokenizer.pad_token_id, -100
        )  # [batch_size, max_len]
        # targets = targets.masked_fill((batch["tokens"].token_type_ids == 0)[:,1:], -100)
        targets = targets.masked_fill((batch["tokens"].token_type_ids == 0), -100)
        input_embeds = self.wrap_emb(batch)
        outputs = self.llama_model(
            inputs_embeds=input_embeds,
            attention_mask=batch["tokens"].attention_mask,
            return_dict=True,
            labels=targets,
            use_cache=True,
        )
        return outputs
    
    def forward(self, batch):
        targets = batch["tokens"].input_ids.masked_fill(
            batch["tokens"].input_ids == self.llama_tokenizer.pad_token_id, -100
        )  # [batch_size, max_len]

        # 确保 token_type_ids 与 targets 维度对齐
        token_type_mask = (batch["tokens"].token_type_ids == 0)
        
        # 如果维度不匹配，调整 token_type_mask（对齐到 targets 的长度）
        if token_type_mask.shape[1] < targets.shape[1]:
            # 在末尾填充一列（False 表示不进行掩码）
            padding = torch.zeros(
                (token_type_mask.shape[0], 1), 
                dtype=torch.bool, 
                device=token_type_mask.device
            )
            token_type_mask = torch.cat([token_type_mask, padding], dim=1)
        elif token_type_mask.shape[1] > targets.shape[1]:
            token_type_mask = token_type_mask[:, :targets.shape[1]]

        # 应用掩码（跳过第一个 token）
        token_type_mask[:, 0] = False  # 保留第一个 token
        targets = targets.masked_fill(token_type_mask, -100)

        input_embeds = self.wrap_emb(batch)
        outputs = self.llama_model(
            inputs_embeds=input_embeds,
            attention_mask=batch["tokens"].attention_mask,
            return_dict=True,
            labels=targets,
            use_cache=True
        )
        return outputs

    def generate(
        self,
        batch,
        temperature=0.8,
        do_sample=False,
        num_beams=1,
        max_gen_length=1,
        min_gen_length=1,
        repetition_penalty=1.0,
        length_penalty=1.0,
        num_return_sequences=1,
        return_probs=False,
    ):
        input_embeds = self.wrap_emb(batch)

        # 启用output_logits以获取预测logits
        output = self.llama_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=batch["tokens"].attention_mask,
            temperature=temperature,
            do_sample=do_sample,
            num_beams=num_beams,
            max_new_tokens=max_gen_length,
            min_new_tokens=min_gen_length,
            pad_token_id=self.llama_tokenizer.pad_token_id,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            num_return_sequences=num_return_sequences,
            output_scores=True,  # 返回预测logits
            return_dict_in_generate=True,  # 返回结构化结果
        )

        # 解码生成的文本
        generate_ids = output.sequences
        output_text = self.llama_tokenizer.batch_decode(
            generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        # print(f"output_text:{output_text}")
        outputs = [text.strip() for text in output_text]
        # print(f"outputs:{outputs}")

        if return_probs:
            # 计算每个token的概率
            probs = []
            for seq_idx, seq in enumerate(generate_ids):
                seq_probs = []
                for step, token_id in enumerate(seq):
                    if step >= len(output.scores):  # 输入部分的token没有对应的预测分数
                        continue
                    # 获取该位置的logits
                    logits = output.scores[step][seq_idx]
                    # 计算softmax概率
                    token_probs = torch.softmax(logits / temperature, dim=-1)
                    # 获取top 5概率
                    top_probs = [
                        {"token": self.llama_tokenizer.decode(i), "prob": p.item()}
                        for p, i in zip(*token_probs.topk(5))
                    ]
                    # print(f"top_probs: {top_probs}")
                    if step == 0:
                        flag_true, flag_false = True, True
                        true_prob, false_prob = 0, 0
                        for item in top_probs:
                            if item["token"] == "正确":
                                true_prob = item["prob"]
                                flag_true = False
                                break
                        for item in top_probs:
                            if item["token"] == "错误":
                                false_prob = item["prob"]
                                flag_false = False
                                break
                        if flag_true and flag_false:
                            # top_probs.append({"pred_token_prob:{0.5}"})
                            # probs.append(top_probs)
                            probs.append(0.5)
                        else:
                            # top_probs.append(
                            #     {f"pred_token_prob:{true_prob / (true_prob + false_prob)}"}
                            # )
                            # probs.append(top_probs)
                            probs.append(true_prob / (true_prob + false_prob))

            return outputs, probs

        return outputs

    def training_step(self, batch, batch_idx):
        if self.scheduler:
            self.scheduler.step(
                self.trainer.global_step, self.current_epoch, self.trainer.max_steps
            )
        if batch["flag"]:
            for name, param in self.q_projector.named_parameters():
                param.requires_grad = False
            for name, param in self.qa_projector.named_parameters():
                param.requires_grad = False
        else:
            for name, param in self.q_projector.named_parameters():
                param.requires_grad = True
            for name, param in self.qa_projector.named_parameters():
                param.requires_grad = True
        out = self(batch)
        loss = self.configure_loss(out)
        self.log("loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log(
            "lr",
            self.scheduler.optimizer.param_groups[0]["lr"],
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "global_step_num",
            self.trainer.global_step,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def on_validation_epoch_start(self):
        self.val_content = {"generate": [], "real": [], "prob": []}

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        generate_outputs, generate_probs = self.generate(batch, return_probs=True)
        output = []
        for i, (generate_text, generate_prob) in enumerate(
            zip(generate_outputs, generate_probs)
        ):
            real = batch["correct_answer"][i]
            generate_text = generate_text.strip().split("\n")[0]
            output.append((generate_text, real, generate_prob))
        return output

    def on_validation_batch_end(self, outputs, batch, batch_idx, dataloader_idx):
        for generate, real, prob in outputs:
            self.val_content["generate"].append(generate)
            self.val_content["real"].append(real)
            self.val_content["prob"].append(prob)

    def on_validation_epoch_end(self):
        # print(f"{'='*20}validation starting{'='*20}")
        # 检查是否在分布式环境中
        if torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()

            # 收集所有进程的数据
            all_generate = [None] * world_size
            all_real = [None] * world_size
            all_probs = [None] * world_size

            # 使用all_gather_object收集所有进程的数据
            torch.distributed.all_gather_object(
                all_generate, self.val_content["generate"]
            )
            torch.distributed.all_gather_object(all_real, self.val_content["real"])
            torch.distributed.all_gather_object(all_probs, self.val_content["prob"])

            # 只在主进程处理完整数据
            if rank == 0:
                # 合并所有进程的数据
                full_generate = []
                full_real = []
                full_probs = []

                for i in range(world_size):
                    full_generate.extend(all_generate[i])
                    full_real.extend(all_real[i])
                    full_probs.extend(all_probs[i])

                # 创建完整的数据集
                self.val_content = {
                    "generate": full_generate,
                    "real": full_real,
                    "prob": full_probs,
                }

                # 保存结果
                df = DataFrame(self.val_content)
                os.makedirs(self.hparams.output_dir, exist_ok=True)
                df.to_csv(op.join(self.hparams.output_dir, "valid2.csv"))

                # 计算指标
                acc = self.calculate_acc({"generate": full_generate, "real": full_real})
                auc = self.calculate_auc({"prob": full_probs, "real": full_real})
            else:
                # 非主进程设置空值
                acc = 0.0
                # print(f"acc_NOT_host:{auc}")
                auc = 0.0
                # print(f"auc_NOT_host:{auc}")
        else:
            # 非分布式环境直接处理
            df = DataFrame(self.val_content)
            os.makedirs(self.hparams.output_dir, exist_ok=True)
            df.to_csv(op.join(self.hparams.output_dir, "valid.csv"))
            acc = self.calculate_acc(self.val_content)
            auc = self.calculate_auc(self.val_content)

        # 所有进程记录指标（分布式环境中会自动同步）
        acc = torch.tensor(acc).to(self.device)
        auc = torch.tensor(auc).to(self.device)
        torch.distributed.broadcast(acc, src=0)
        torch.distributed.broadcast(auc, src=0)
        self.log(
            "valid_acc",
            acc,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
        )
        self.log(
            "valid_auc",
            auc,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
        )

        # 清空内容为下一轮验证做准备
        self.val_content = {"generate": [], "real": [], "prob": []}
    def on_test_epoch_start(self):
        self.test_content = {
            "generate": [],
            "real": [],
            "prob": [],
        }
    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        generate_outputs, generate_probs = self.generate(batch, return_probs=True)
        # print(f"Test Step - Generated outputs: {generate_outputs}")  # 调试打印
        # print(f"Test Step - Generated probs: {generate_probs}")     # 调试打印
        output = []
        for i, (generate_text, generate_prob) in enumerate(
            zip(generate_outputs, generate_probs)
        ):
            real = batch["correct_answer"][i]
            generate_text = generate_text.strip().split("\n")[0]
            output.append((generate_text, real, generate_prob))
        return output

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx):
        for generate, real, prob in outputs:
            self.test_content["generate"].append(generate)
            self.test_content["real"].append(real)
            self.test_content["prob"].append(prob)

    def on_test_epoch_end(self):
        # 检查是否在分布式环境中
        if torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()

            # 收集所有进程的数据
            all_generate = [None] * world_size
            all_real = [None] * world_size
            all_probs = [None] * world_size

            # 使用all_gather_object收集所有进程的数据
            torch.distributed.all_gather_object(
                all_generate, self.test_content["generate"]
            )
            torch.distributed.all_gather_object(all_real, self.test_content["real"])
            torch.distributed.all_gather_object(all_probs, self.test_content["prob"])

            # 只在主进程处理完整数据
            if rank == 0:
                # 合并所有进程的数据
                full_generate = []
                full_real = []
                full_probs = []

                for i in range(world_size):
                    full_generate.extend(all_generate[i])
                    full_real.extend(all_real[i])
                    full_probs.extend(all_probs[i])

                # 创建完整的数据集
                self.test_content = {
                    "generate": full_generate,
                    "real": full_real,
                    "prob": full_probs,
                }

                # 保存结果
                df = DataFrame(self.test_content)
                os.makedirs(self.hparams.output_dir, exist_ok=True)
                df.to_csv(op.join(self.hparams.output_dir, "test.csv"))

                # 计算指标
                acc = self.calculate_acc({"generate": full_generate, "real": full_real})
                auc = self.calculate_auc({"prob": full_probs, "real": full_real})
            else:
                # 非主进程设置空值
                acc = 0.0
                auc = 0.0
        else:
            # 非分布式环境直接处理
            df = DataFrame(self.test_content)
            os.makedirs(self.hparams.output_dir, exist_ok=True)
            df.to_csv(op.join(self.hparams.output_dir, "test.csv"))
            acc = self.calculate_acc(self.test_content)
            auc = self.calculate_auc(self.test_content)

        # 所有进程记录指标（分布式环境中会自动同步）
        acc = torch.tensor(acc).to(self.device)
        auc = torch.tensor(auc).to(self.device)
        torch.distributed.broadcast(acc, src=0)
        torch.distributed.broadcast(auc, src=0)
        self.log(
            "test_acc",
            acc,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
        )
        self.log(
            "test_auc",
            auc,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
        )

        # 清空内容为下一轮验证做准备
        self.test_content = {"generate": [], "real": [], "prob": []}

    def configure_optimizers(self):
        if hasattr(self.hparams, "weight_decay"):
            weight_decay = self.hparams.weight_decay
        else:
            weight_decay = 0
        optimizer = torch.optim.Adam(
            [
                {
                    "params": self.qa_projector.parameters(),
                    "lr": self.hparams.lr,
                    "weight_decay": weight_decay,
                },
                {
                    "params": self.q_projector.parameters(),
                    "lr": self.hparams.lr,
                    "weight_decay": weight_decay,
                },
                {"params": self.llama_model.parameters(), "lr": self.hparams.lr},
            ]
        )

        if self.hparams.lr_scheduler is None:
            return optimizer
        else:
            max_step = self.trainer.max_steps
            warmup_steps = max_step // 20
            print(f"max_step: {max_step}")
            print(f"warmup_steps: {warmup_steps}")
            if self.hparams.lr_scheduler == "cosine":
                self.scheduler = LinearWarmupCosineLRScheduler(
                    optimizer,
                    max_step=max_step,
                    min_lr=self.hparams.lr_decay_min_lr,
                    init_lr=self.hparams.lr,
                    warmup_steps=warmup_steps,
                    warmup_start_lr=self.hparams.lr_warmup_start_lr,
                )
            else:
                self.scheduler = None
                raise ValueError("Invalid lr_scheduler type!")
            return optimizer

    def configure_loss(self, out, labels=None):
        loss = self.hparams.loss.lower()
        if loss == "lm":
            return out.loss
        else:
            raise ValueError("Invalid Loss Type!")

    def on_save_checkpoint(self, checkpoint):
        if self.hparams.save == "part":
            checkpoint.pop("optimizer_states")
            to_be_removed = []
            for key, value in checkpoint["state_dict"].items():
                try:
                    if not self.get_parameter(key).requires_grad:
                        to_be_removed.append(key)
                except AttributeError:
                    to_be_removed.append(key)
            for key in to_be_removed:
                checkpoint["state_dict"].pop(key)
        elif self.hparams.save == "all":
            pass

    def load_llm(self, llm_path):
        ## 加载模型, 加入特殊字符
        print("Loading LLAMA")
        self.llama_tokenizer = AutoTokenizer.from_pretrained(llm_path, use_fast=False)
        self.llama_tokenizer.pad_token = self.llama_tokenizer.eos_token
        self.llama_tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        self.llama_tokenizer.padding_side = "right"
        self.llama_tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    "[PH]",
                    "[HistoryEmb]",
                    "[CurEmb]",
                    "[CurResEmb]",
                    "<incorrect>",
                    "<correct>",
                ]
            }
        )
        print(f"llm_path:{llm_path}")
        self.llama_model = AutoModelForCausalLM.from_pretrained(
            llm_path, torch_dtype=torch.bfloat16
        )
        self.llama_model.resize_token_embeddings(len(self.llama_tokenizer))

        ## 设置微调方式
        if self.hparams.llm_tuning == "lora":
            if self.hparams.peft_dir:
                self.llama_model = PeftModel.from_pretrained(
                    self.llm_model, self.hparams.peft_dir, is_trainable=True
                )
            else:
                if self.hparams.peft_config:
                    peft_config = LoraConfig(
                        **LoraConfig.from_json_file(self.hparams.peft_config)
                    )
                else:
                    peft_config = LoraConfig(
                        task_type=TaskType.CAUSAL_LM,
                        inference_mode=False,
                        r=self.hparams.lora_r,
                        lora_alpha=self.hparams.lora_alpha,
                        lora_dropout=self.hparams.lora_dropout,
                        target_modules=[
                            "k_proj",
                            "v_proj",
                            "q_proj",
                            "o_proj",
                            "gate_proj",
                            "up_proj",
                            "down_proj",
                        ],
                    )
                self.peft_config = peft_config
                self.llama_model = get_peft_model(self.llama_model, peft_config)
            self.llama_model.print_trainable_parameters()
        elif self.hparams.llm_tuning == "freeze":
            for name, param in self.llama_model.named_parameters():
                param.requires_grad = False
        elif self.hparams.llm_tuning == "freeze_lora":
            if self.hparams.peft_dir:
                self.llama_model = PeftModel.from_pretrained(
                    self.llm_model, self.hparams.peft_dir, is_trainable=True
                )
            else:
                if self.hparams.peft_config:
                    peft_config = LoraConfig(
                        **LoraConfig.from_json_file(self.hparams.peft_config)
                    )
                else:
                    peft_config = LoraConfig(
                        task_type=TaskType.CAUSAL_LM,
                        inference_mode=False,
                        r=self.hparams.lora_r,
                        lora_alpha=self.hparams.lora_alpha,
                        lora_dropout=self.hparams.lora_dropout,
                        target_modules=[
                            "k_proj",
                            "v_proj",
                            "q_proj",
                            "o_proj",
                            "gate_proj",
                            "up_proj",
                            "down_proj",
                        ],
                    )
                self.peft_config = peft_config
                self.llama_model = get_peft_model(self.llama_model, peft_config)
            for name, param in self.llama_model.named_parameters():
                param.requires_grad = False
            self.llama_model.print_trainable_parameters()
        else:
            raise NotImplementedError()

        print("Loading LLAMA Done")

    def instancialize(self, Model, **other_args):
        class_args = inspect.getargspec(Model.__init__).args[1:]
        inkeys = self.hparams.keys()
        args1 = {}
        for arg in class_args:
            if arg in inkeys:
                args1[arg] = getattr(self.hparams, arg)
        args1.update(other_args)
        return Model(**args1)

    # 加载传统KT模型
    def load_rec_model(self, rec_model_path):
        print("Loading Rec Model")
        # print(f"rec_model_path:{rec_model_path}")
        with open(os.path.join(rec_model_path, "config.json"), "r") as f:
            config = json.load(f)

        model_config = copy.deepcopy(config["model_config"])
        for remove_item in ["use_wandb", "learning_rate", "add_uuid", "l2"]:
            if remove_item in model_config:
                del model_config[remove_item]

        if "qikt" in rec_model_path:
            self.rec_model = QIKT(
                num_q=config["data_config"]["num_q"],
                num_c=config["data_config"]["num_c"],
                max_concepts=config["data_config"]["max_concepts"],
                **model_config,
                emb_type=config["params"]["emb_type"],
                emb_path=config["data_config"]["emb_path"],
                device=self.rec_device,
            )
            self.rec_size = model_config["emb_size"]
            self.rec_model = self.rec_model.to(self.rec_device)

        if "qdkt" in rec_model_path:
            self.rec_model = QDKT(num_q=config["data_config"]["num_q"],
                num_c=config["data_config"]["num_c"],
                max_concepts=config["data_config"]["max_concepts"],
                **model_config,
                emb_type=config["params"]["emb_type"],
                emb_path=config["data_config"]["emb_path"],
                device=self.rec_device
            )
            self.rec_size = model_config["emb_size"]
            self.rec_model = self.rec_model.to(self.rec_device)

        if "qikt" not in rec_model_path:
            net = torch.load(os.path.join(rec_model_path, "qid_model.ckpt"))
        else:
            net = torch.load(os.path.join(rec_model_path, "iekt_model.ckpt"))
        print(f"rec_model is {self.rec_model}")
        self.rec_model.load_state_dict(net)
        self.rec_size = model_config["emb_size"]

        for name, param in self.rec_model.named_parameters():
            param.requires_grad = False
        print("Loding KT model Done")

    def load_projector(self):
        name = self.hparams.model_name
        camel_name = "".join([i.capitalize() for i in name.split("_")])
        try:
            Model = getattr(
                importlib.import_module("." + name, package=__package__), camel_name
            )
        except:
            raise ValueError(
                f"Invalid Module File Name or Invalid Class Name {name}.{camel_name}!"
            )
        # 映射, 纬度变换
        if self.hparams.rec_embed in ["QIKT"]:
            self.qa_projector = self.instancialize(
                Model,
                rec_size=self.rec_model.emb_size * 4,
                llm_size=self.llama_model.config.hidden_size,
            )
            self.q_projector = self.instancialize(
                Model,
                rec_size=self.rec_model.emb_size * 2,
                llm_size=self.llama_model.config.hidden_size,
            )
        else:
            self.qa_projector = self.instancialize(
                Model,
                rec_size=self.rec_model.emb_size,
                llm_size=self.llama_model.config.hidden_size,
            )
            self.q_projector = self.instancialize(
                Model,
                rec_size=self.rec_model.emb_size,
                llm_size=self.llama_model.config.hidden_size,
            )

    def encode_items(self, c_data, q_data=None, target=None):

        if self.hparams.rec_embed in ["QIKT"]:
            _, emb_qca, emb_qc, emb_q, emb_c = self.rec_model.model.que_emb(
                q_data, c_data, target
            )  # [batch_size,emb_size*4],[batch_size,emb_size*2],[batch_size,emb_size*1],[batch_size,emb_size*1]
            # print(f"emb_qca:{emb_qca.shape}, emb_qc:{emb_qc.shape}")

        if self.hparams.rec_embed in ["QDKT"]:
            x = q_data + self.rec_model.num_q * target
            qa_embed_data = self.rec_model.model.interaction_emb(x)

        if self.hparams.rec_embed in ["QIKT"]:
            q_txt_embs = self.q_projector(emb_qc)
            qa_txt_embs = self.qa_projector(emb_qca)
        elif self.hparams.rec_embed in ["QDKT"]:
            qa_txt_embs = self.qa_projector(qa_embed_data)
            q_txt_embs = None
        else:
            q_txt_embs = self.q_projector(q_embed_data)
            qa_txt_embs = self.qa_projector(qa_embed_data)
        return q_txt_embs, qa_txt_embs

    def embed_tokens(self, token_ids):
        embeds = self.llama_model.base_model.embed_tokens(token_ids)
        return embeds

    def wrap_emb(self, batch):
        input_embeds = self.llama_model.get_input_embeddings()(
            batch["tokens"].input_ids
        )

        # 获取特殊字符的ID
        his_token_id = self.llama_tokenizer(
            "[HistoryEmb]", return_tensors="pt", add_special_tokens=False
        ).input_ids.item()
        cur_token_id = self.llama_tokenizer(
            "[CurEmb]", return_tensors="pt", add_special_tokens=False
        ).input_ids.item()
        target_token_id = self.llama_tokenizer(
            "[CurResEmb]", return_tensors="pt", add_special_tokens=False
        ).input_ids.item()

        # 将历史序列, candidate和target进行编码-->历史序列, 当前题, True/False
        _, his_item_embeds = self.encode_items(
            batch["hist_cid"], batch["hist_qid"], batch["hist_rid"]
        )
        cur_item_embeds, _ = self.encode_items(
            batch["cur_cid"], batch["cur_qid"], batch["cur_rid"]
        )

        for i in range(len(batch["len_seq"])):
            # 遍历每个序列, 逐个将各个placeholder替换为由历史序列、候选物品和目标物品编码得到的嵌入
            if (batch["tokens"].input_ids[i] == his_token_id).nonzero().shape[0] > 0:
                idx_tensor = (
                    (batch["tokens"].input_ids[i] == his_token_id).nonzero().view(-1)
                )
                # print(f"batch_i:{batch['len_seq'][i].item()}")
                for idx, item_emb in zip(
                    idx_tensor, his_item_embeds[i, : batch["len_seq"][i].item()]
                ):
                    input_embeds[i, idx] = item_emb
            if self.hparams.rec_embed not in ["QDKT"]:
                if (batch["tokens"].input_ids[i] == cur_token_id).nonzero().shape[0] > 0:
                    idx_tensor = (
                        (batch["tokens"].input_ids[i] == cur_token_id).nonzero().view(-1)
                    )
                    for idx, item_emb in zip(
                        idx_tensor, cur_item_embeds[i, : batch["len_cans"][i].item()]
                    ):
                        input_embeds[i, idx] = item_emb
            if (batch["tokens"].input_ids[i] == target_token_id).nonzero().shape[0] > 0:
                target_res_embeds, _ = self.encode_items(batch["cur_rid"])
                idx = (batch["tokens"].input_ids[i] == target_token_id).nonzero().item()
                input_embeds[i, idx] = target_res_embeds[i]
        return input_embeds

    # 指标计算：准确率 (Accuracy)
    def calculate_acc(self, eval_content):
        correct_num = 0
        total_num = len(eval_content["real"])  # 总样本数量

        for i, generate in enumerate(eval_content["generate"]):
            real = eval_content["real"][i]
            # 去除首尾空白并统一为小写
            generate = generate.strip().lower()
            real = real.strip().lower()

            # 如果预测值与真实值相符，则计为正确
            if real == generate:
                correct_num += 1

        # 计算准确率
        acc = correct_num / total_num if total_num > 0 else 0
        acc = round(acc, 4)
        return acc

    def calculate_auc(self, eval_content):
        # 准备真实标签和预测概率
        true_labels = []
        pred_probs = []

        for i in range(len(eval_content["real"])):
            # 获取真实标签（转换为0/1）
            real = eval_content["real"][i].strip()
            
            if real in ["True", "False"]:
                true_label = 1 if real == "True" else 0  # 假设"true"为正类
            if real in ["正确", "错误"]:
                true_label = 1 if real == "正确" else 0  # 假设"true"为正类
            prob = eval_content["prob"][i]

            true_labels.append(true_label)
            pred_probs.append(prob)

        auc = round(roc_auc_score(true_labels, pred_probs), 4)
        return auc
