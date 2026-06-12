import ml_collections


def get_config():
  config = ml_collections.ConfigDict()
  # training
  config.eval = eval = ml_collections.ConfigDict()
  eval.run_name = 'UNETR'
  eval.output = "/results/"
  eval.output_mf = "/results/"
  eval.thr_start = -9   #-16 #-4
  eval.thr_end = -8  #-14 #-2
  eval.thr_step = 0.01
  eval.fpr = [0.0, 0.01]  #Shifts-T2      #[0.01, 0.04075]BraTS-T2     #[1e-5, 0.01]WMH    #[0.0001, 0.01]ATLAS    #[0.0001, 0.01]BraTS       #[6e-5, 0.01]Shifts
  eval.calc_thr = False
  eval.opt_thr = -1.21
  eval.thr_fpr = [-1.21, -18.27291]  #Shifts-T2 #[-15.60872, -16.14]BraTS-T2 #[-3.34, -15.03092]WMH    #[-2.35, -16.85125]ATLAS    #[-7.9,-15.43752]BraTS        #[-3.44, -13.8536]Shifts
  eval.data_is_healthy = False
  if eval.calc_thr:
    assert eval.data_is_healthy
  eval.distribution = False
  eval.save = False
  
  
  config.accelerator = accelerator = ml_collections.ConfigDict()
  accelerator.checkpoint = 17

  config.data = data = ml_collections.ConfigDict()
  data.dataset = ""
  data.data_type = 'T2w'
  data.image_size = 96
  data.batch_size = 1
  data.num_channels = 1
  data.workers = 1

  config.model = model = ml_collections.ConfigDict()
  model.num_classes = 2



  config.postprocessing = postprocessing = ml_collections.ConfigDict()
  postprocessing.kernel_size = 4


  config.seed = 42

  return config
