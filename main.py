import os
import pytorch_lightning as pl
from argparse import ArgumentParser
from pytorch_lightning import Trainer
import pytorch_lightning.callbacks as plc
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
from model.model_interface4kt_g3 import MInterface4KT4G3
from model.model_interface4kt_g7 import MInterface4KT4G7
from data.data_interface4kt_cl import DInterface4KT_CL
from data.data_interface4kt_cn_cl import DInterface4KT_CN_CL
from utils import *
from transformers import LlamaForCausalLM, LlamaTokenizer


def load_callbacks(args):
    callbacks = []
    callbacks.append(
        plc.EarlyStopping(monitor="valid_auc", mode="max", patience=10, min_delta=0.001)
    )

    callbacks.append(
        plc.ModelCheckpoint(
            monitor="valid_auc",
            dirpath=args.ckpt_dir,
            filename="{epoch:02d}-{valid_auc:.4f}",
            save_top_k=-1,
            mode="max",
            save_last=True,
            # train_time_interval=args.val_check_interval
            every_n_train_steps=1,  # 每 1000 步保存一次# every_n_epochs=1,
        )
    )

    if args.lr_scheduler:
        callbacks.append(plc.LearningRateMonitor(logging_interval="step"))
    return callbacks


def main(args):
    pl.seed_everything(args.seed)

    if args.dataset in ["math_g7"]:
        args.prompt_path = "./prompt/kt_ch.txt"  # 添加新参数并赋默认值
    else:
        args.prompt_path = "./prompt/kt_en.txt"  # 添加新参数并赋默认值
    if args.dataset in ["think"]:
        model = MInterface4KT4G3(**vars(args))
    else:
        model = MInterface4KT4G7(**vars(args))

    if args.ckpt_path:
        ckpt = torch.load(args.ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=False)
        print("load checkpoints from {}".format(args.ckpt_path))

    if args.dataset in ["math_g7"]:
        data_module = DInterface4KT_CN_CL(
            llm_tokenizer=model.llama_tokenizer, **vars(args)
        )
    else:
        data_module = DInterface4KT_CL(
            llm_tokenizer=model.llama_tokenizer, **vars(args)
        )
    print(f"training_data:{len(data_module.trainset)}")
    print(f"val_data:{len(data_module.valset)}")
    print(f"test_data:{len(data_module.testset)}")


    total_gpus = args.num_nodes * args.num_gpus_per_node
    print(f"total_gpus:{total_gpus}")

    effective_batch_size = args.batch_size * args.accumulate_grad_batches * total_gpus
    print(f"effective_batch_size:{effective_batch_size}")

    args.max_steps = len(data_module.trainset) * args.max_epochs // effective_batch_size
    print(f"max_steps:{args.max_steps}")

    logger = TensorBoardLogger(save_dir="./log/", name=args.log_dir)
    args.callbacks = load_callbacks(args)
    args.logger = logger
    if not os.path.exists(args.ckpt_dir):
        os.makedirs(args.ckpt_dir)

    if args.num_gpus_per_node > 1 or args.num_nodes > 1:
        trainer = Trainer.from_argparse_args(
            args,
            precision="bf16",  
            accelerator="gpu",  
            devices=args.num_gpus_per_node,  
            num_nodes=args.num_nodes,  
            strategy=(
                "ddp" if args.num_gpus_per_node > 1 or args.num_nodes > 1 else "auto"
            ),  
            num_sanity_val_steps=0,  
            enable_progress_bar=True,
            enable_model_summary=True,
            val_check_interval=args.eval_step,  
        )
    else:
        trainer = Trainer.from_argparse_args(
            args,
            precision="bf16",  
            accelerator="gpu",  
            devices=args.num_gpus_per_node,  
            num_nodes=args.num_nodes,  
            num_sanity_val_steps=0,  
            enable_progress_bar=True,
            enable_model_summary=True,
            val_check_interval=args.eval_step,  
        )

    if args.auto_lr_find:
        lr_finder = trainer.tuner.lr_find(
            model=model,
            datamodule=data_module,
            min_lr=1e-10,
            max_lr=1e-3,
            num_training=100,
        )
        fig = lr_finder.plot(suggest=True)
        fig_path = "lr_finder.png"
        fig.savefig(fig_path)
        print("Saving to {}".format(fig_path))
        model.hparams.lr = lr_finder.suggestion()

    if args.mode == "train":
        trainer.fit(model=model, datamodule=data_module)
    else:
        trainer.test(model=model, datamodule=data_module)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn")
    parser = ArgumentParser()

    parser.add_argument("--accelerator", default="gpu", type=str)
    parser.add_argument("--devices", default=-1, type=int)
    parser.add_argument("--precision", default="bf16", type=str)
    parser.add_argument("--amp_backend", default="native", type=str)

    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--num_nodes", type=int, default=2, help="Number of GPUs")
    parser.add_argument(
        "--num_gpus_per_node",
        type=int,
        default=2,
        help="Number of GPUs to use (0 for CPU)",
    )
    parser.add_argument("--eval_step", type=int, default=200, help="val_check_interval")
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--seed", default=1234, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--accumulate_grad_batches", default=8, type=int)
    parser.add_argument("--check_val_every_n_epoch", default=1, type=int)

    parser.add_argument(
        "--lr_scheduler", default="cosine", choices=["cosine"], type=str
    )
    parser.add_argument("--lr_decay_min_lr", default=1e-9, type=float)
    parser.add_argument("--lr_warmup_start_lr", default=1e-7, type=float)
    parser.add_argument("--gradient_clipping", default=1, type=float)

    parser.add_argument("--load_best", action="store_true")
    parser.add_argument("--load_dir", default=None, type=str)
    parser.add_argument("--load_ver", default=None, type=str)
    parser.add_argument("--load_v_num", default=None, type=int)

    parser.add_argument("--dataset", default="movielens_data", type=str)
    parser.add_argument("--data_dir", default="data/ref/movielens1m", type=str)
    parser.add_argument("--fold", default=0, type=int)
    parser.add_argument("--fewshot_num", default=16, type=int)
    parser.add_argument("--model_name", default="mlp_projector", type=str)
    parser.add_argument("--loss", default="lm", type=str)
    parser.add_argument("--weight_decay", default=1e-5, type=float)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--ckpt_dir", default="./checkpoints/", type=str)
    parser.add_argument("--log_dir", default="movielens_logs", type=str)
    parser.add_argument("--rec_size", default=64, type=int)
    parser.add_argument("--padding_item_id", default=1682, type=int)
    parser.add_argument("--llm_path", type=str)
    parser.add_argument(
        "--rec_model_path", default="./rec_model/SASRec_ml1m.pt", type=str
    )
    parser.add_argument("--output_dir", default="./output/", type=str)
    parser.add_argument("--ckpt_path", type=str)
    parser.add_argument("--rec_embed", default="SASRec", type=str)
    parser.add_argument("--aug_prob", default=0.5, type=float)
    parser.add_argument("--mode", default="train", choices=["train", "test"], type=str)
    parser.add_argument("--auto_lr_find", default=False, action="store_true")
    parser.add_argument(
        "--metric", default="valid_auc", choices=["valid_auc", "valid_acc"], type=str
    )
    parser.add_argument("--max_epochs", default=10, type=int)
    parser.add_argument("--save", default="part", choices=["part", "all"], type=str)

    # Finetuning
    parser.add_argument(
        "--llm_tuning",
        default="lora",
        choices=["lora", "freeze", "freeze_lora"],
        type=str,
    )
    parser.add_argument("--peft_dir", default=None, type=str)
    parser.add_argument("--peft_config", default=None, type=str)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--lora_alpha", default=32, type=int)
    parser.add_argument("--lora_dropout", default=0.1, type=float)
    parser.add_argument("--target_modules", default="q_proj,v_proj", type=str)

    args = parser.parse_args()

    main(args)
