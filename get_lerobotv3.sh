export HF_LEROBOT_HOME=/vendor/lerobot

python XPolicyLab/scripts/transform_lerobot_v30_format.py \
  "demo.*.aloha_agilex" \
  --repo_id robotwin_demo_aloha_agilex_v30 \
  --max_episode 50
