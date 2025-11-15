# for japanese_preprocess_step for pretrain_a


'''
  //first step, train emotional voice (高道先生のjvnv corpus)   
  //second step, many speaker datasets train (many files and llow epochs) can few-shot generation  

python .\tools\preprocess_japanese.py --manifest output/jvnv_asr_opt/slicer_opt.list --tokenizer checkpoints/japanese_bpe.model --output-dir processed_data_pretrain_a  

# create json pair file
'''
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_pretrain_a/train_manifest.jsonl --output ./processed_data/train_manifest_2.jsonl  
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_pretrain_a/val_manifest.jsonl --output ./processed_data/val_manifest_2.jsonl  

python tools/tokenizer/train_bpe.py --manifest ./processed_data_pretrain_a/train_manifest.jsonl --output-prefix ./checkpoints/japanese_bpe_a   

python trainers/train_gpt_v2.py --train-manifest ./processed_data_pretrain_aa/train_manifest_2.jsonl --val-manifest ./processed_data_pretrain_a/val_manifest_2.jsonl --tokenizer checkpoints/japanese_bpe_a.model --epochs 1 --steps 0 --batch-size 1  
'''
---


# for japanese_preprocess_step for pretrain_b

python .\tools\preprocess_japanese.py --manifest output/asr_opt/slicer_opt_67.list --tokenizer checkpoints/japanese_bpe.model --output-dir processed_data_pretrain_002_003
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_pretrain_002_003/train_manifest.jsonl --output ./processed_data_pretrain_002_003/train_manifest_2.jsonl  
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_pretrain_002_003/val_manifest.jsonl --output ./processed_data_pretrain_002_003/val_manifest_2.jsonl  

python trainers/train_gpt_v2.py --train-manifest ./processed_data_pretrain_002_003/train_manifest_2.jsonl --val-manifest ./processed_data_pretrain_002_003/val_manifest_2.jsonl --tokenizer checkpoints/japanese_bpe.model --epochs 1  --batch-size 1  --warmup-steps 1000 --amp 
# 6cycleめ 002_003からウォーミングをなくした

download preretrain model  
https://huggingface.co/WariHima/index-tts-japanese-prosody  
downlod other model for index-tts2
https://huggingface.co/IndexTeam/IndexTTS-2/tree/main

easy dataset setting (recommend)  
slice audio and asr audio use gpt-sovits webui  
'''
python gpt-sovits_webui.py  
'''

current work only japanese asr
use faster whisper and language "ja"


#  single speeker ft demo (amitaro's corpus, she licensed corpus)
'''
python .\tools\preprocess_japanese.py --manifest output/asr_opt_ami/slicer_opt.list --tokenizer checkpoints/japanese_bpe.model --output-dir processed_data_amitaro  
   
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_amitaro/train_manifest.jsonl --output ./processed_data_amitaro/train_manifest_2.jsonl  
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_amitaro/val_manifest.jsonl --output ./processed_data_amitaro/val_manifest_2.jsonl  
  
python trainers/train_gpt_v2.py --train-manifest ./processed_data_amitaro/train_manifest_2.jsonl --val-manifest ./processed_data_amitaro/val_manifest_2.jsonl --tokenizer checkpoints/japanese_bpe.model --epochs 5  --batch-size 1 --warmup-steps 0 --amp


#  single speeker ft demo (amitaro's corpus, she licensed corpus)
'''
python .\tools\preprocess_japanese.py --manifest output/asr_opt_ami_yofukashi/slicer_opt_ami_yofukashi.list --tokenizer checkpoints/japanese_bpe.model --output-dir processed_data_ami_yofukashi
   
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_ami_yofukashi/train_manifest.jsonl --output ./processed_data_ami_yofukashi/train_manifest_2.jsonl  
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_ami_yofukashi/val_manifest.jsonl --output ./processed_data_ami_yofukashi/val_manifest_2.jsonl  
  
python trainers/train_gpt_v2.py --train-manifest ./processed_data_ami_yofukashi/train_manifest_2.jsonl --val-manifest ./processed_data_ami_yofukashi/val_manifest_2.jsonl --tokenizer checkpoints/japanese_bpe.model --epochs 1  --batch-size 1 --warmup-steps 0 --amp


#  single speeker ft demo (jvnv corpus, cc by sa 4.0 )
'''
python .\tools\preprocess_japanese.py --manifest output/asr_opt_jvnv_f1/slicer_opt_jvnv_f1.list --tokenizer checkpoints/japanese_bpe.model --output-dir processed_data_jvnv_f1 
   
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_jvnv_f1/train_manifest.jsonl --output ./processed_data_jvnv_f1/train_manifest_2.jsonl  
python tools/build_gpt_prompt_pairs.py --manifest ./processed_data_jvnv_f1/val_manifest.jsonl --output ./processed_data_jvnv_f1/val_manifest_2.jsonl  
  
python trainers/train_gpt_v2.py --train-manifest ./processed_data_jvnv_f1/train_manifest_2.jsonl --val-manifest ./processed_data_jvnv_f1/val_manifest_2.jsonl --tokenizer checkpoints/japanese_bpe.model --max-steps 100  --batch-size 1 --warmup-steps 0 --amp
