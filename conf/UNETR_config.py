import ml_collections


def get_config():
  config = ml_collections.ConfigDict()
  # training
  config.training = training = ml_collections.ConfigDict()
  training.run_name = 'UNETR'
  training.n_iters = 10000
  training.snapshot_freq = 5000
  training.log_freq = 50
  training.dice_kwargs = {'batch_dice': False, 'smooth': 1e-5, 'do_bg': False}
  training.ce_kwargs = {}
  
  
  config.accelerator = accelerator = ml_collections.ConfigDict()
  accelerator.train_continue = False
  accelerator.checkpoint = 0

  config.data = data = ml_collections.ConfigDict()
  data.dataset = ""
  data.image_size = 96
  data.batch_size = 32
  data.num_channels = 1
  data.workers = 8
  data.data_type = 'T2w'


  config.model = model = ml_collections.ConfigDict()
  model.simclr_ckpt_path = ""
  model.num_classes = 2
  model.vit_freeze = True
  


  config.optim = optim = ml_collections.ConfigDict()
  optim.lr = 1e-4


  config.seed = 42

  return config
