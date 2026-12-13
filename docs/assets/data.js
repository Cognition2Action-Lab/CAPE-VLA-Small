/* Complete experimental dataset extracted directly from the CAPE-VLA paper */
window.CAPE_DATA = {
  // Section: Headline SOTA comparison (10 medium-severity atomic perturbations, LIBERO avg)
  sotaOverall: [
    { name: 'CronusVLA', value: 22.0, ours: false },
    { name: 'Baseline', value: 33.3, ours: false },
    { name: 'AC-MCC Only', value: 55.4, ours: false, highlightSub: true },
    { name: 'LaRA-VLA', value: 60.6, ours: false },
    { name: 'StableVLA', value: 67.6, ours: false },
    { name: 'CAPE-VLA', value: 86.0, ours: true }
  ],

  // Section: Cross-architecture scaling (Table 1 + Section 4.1)
  architectures: {
    transformer: {
      label: '20M Transformer',
      tag: 'Direct Action Regression · σ = 0.5',
      cleanBase: 50.2, cleanOurs: 58.4, cleanBaseSd: 6.8, cleanOursSd: 5.1,
      atomicBase: 30.7, atomicOurs: 52.4, atomicBaseSd: 6.3, atomicOursSd: 4.9,
      atomicSeverity: 'Low-severity atomic',
      suites: [
        { name: 'Spatial', base: 72.6, ours: 78.2 },
        { name: 'Object', base: 52.8, ours: 56.4 },
        { name: 'Goal', base: 58.4, ours: 70.8 },
        { name: 'Long', base: 17.0, ours: 28.2 }
      ]
    },
    diffusion: {
      label: '100M Diffusion',
      tag: 'DiT-B Noise Prediction · σ = 0.5',
      cleanBase: 74.7, cleanOurs: 82.3, cleanBaseSd: 4.4, cleanOursSd: 3.8,
      atomicBase: 60.9, atomicOurs: 76.3, atomicBaseSd: 8.5, atomicOursSd: 5.4,
      atomicSeverity: 'Low-severity atomic',
      suites: [
        { name: 'Spatial', base: 71.2, ours: 80.0 },
        { name: 'Object', base: 86.4, ours: 90.6 },
        { name: 'Goal', base: 69.8, ours: 83.6 },
        { name: 'Long', base: 71.4, ours: 75.0 }
      ]
    },
    qwen: {
      label: '2B Qwen-π₀',
      tag: 'Flow-Matching Velocity · σ = 10',
      cleanBase: 96.0, cleanOurs: 97.2, cleanBaseSd: 0.8, cleanOursSd: 0.4,
      atomicBase: 33.3, atomicOurs: 86.0, atomicBaseSd: null, atomicOursSd: null,
      atomicSeverity: 'Medium-severity atomic',
      suites: [
        { name: 'Spatial', base: 95.0, ours: 96.8 },
        { name: 'Object', base: 97.8, ours: 99.4 },
        { name: 'Goal', base: 96.4, ours: 97.2 },
        { name: 'Long', base: 94.8, ours: 95.4 }
      ]
    }
  },

  // Section: SRCT Curriculum interactive stages
  srctStages: [
    {
      id: 'stage1',
      pill: 'Stage I · Clean',
      title: 'Clean Behavior Acquisition',
      steps: '0 → 6,000 steps',
      stepCount: '6,000',
      summary: 'Learns the nominal observation–language–action mapping purely from unperturbed expert demonstrations with AC-MCC active from step 0.',
      mix: { clean: 100, atomic: 0, twoCh: 0, threeCh: 0 },
      channels: { obs: false, act: false, env: false },
      severity: 'None (Identity δ_id)',
      cleanTsr: 93.5,
      atomicTsr: 55.4,
      atomicNote: 'AC-MCC clean-only baseline',
      equation: 'P_I = δ_id   (p = 0)',
      badge: 'Nominal Skill Acquisition'
    },
    {
      id: 'stage2p1',
      pill: 'Stage II-P1 · Atomic',
      title: 'Atomic Perturbation Adaptation',
      steps: '6,000 → 18,000 steps',
      stepCount: '12,000',
      summary: 'Activates exactly one perturbation channel per training example across Observation, Action, and Environment operators sampled uniformly over Low, Medium, and High severity.',
      mix: { clean: 0, atomic: 100, twoCh: 0, threeCh: 0 },
      channels: { obs: true, act: true, env: true },
      severity: 'Low / Medium / High (uniform)',
      cleanTsr: 94.4,
      atomicTsr: 79.8,
      atomicNote: 'Single-channel hardening',
      equation: 'P_{II-1} = P_atomic   (p = 1, q = 0)',
      badge: 'Single-Channel Robustness'
    },
    {
      id: 'stage2p2',
      pill: 'Stage II-P2 · Comp.',
      title: 'Cross-Channel Composition',
      steps: '18,000 → 27,000 steps',
      stepCount: '9,000',
      summary: 'Exposes the policy to co-occurring disturbances: 90% two-channel compositions and 10% all-three-channel compositions, while AC-MCC caps extreme outlier gradients.',
      mix: { clean: 0, atomic: 0, twoCh: 90, threeCh: 10 },
      channels: { obs: true, act: true, env: true },
      severity: 'Low / Medium / High (uniform)',
      cleanTsr: 95.2,
      atomicTsr: 86.2,
      atomicNote: 'End of Stage II checkpoint',
      equation: 'P_{II-2} = 0.9·P_2ch + 0.1·P_3ch   (p = 1, q = 1)',
      badge: 'Multi-Channel Coupling'
    },
    {
      id: 'stage3',
      pill: 'Stage III · Recovery',
      title: 'Clean-Dominant Recovery',
      steps: '27,000 → 36,000 steps',
      stepCount: '9,000',
      summary: 'Rebalances to 90% clean demonstrations plus 10% weak two-channel compositions (Low/Medium), lifting clean TSR to 96.8% while preserving 86.0% atomic and 94.0% compositional TSR.',
      mix: { clean: 90, atomic: 0, twoCh: 10, threeCh: 0 },
      channels: { obs: true, act: true, env: true },
      severity: 'Low / Medium (weak retention)',
      cleanTsr: 96.8,
      atomicTsr: 86.0,
      atomicNote: 'Final CAPE-VLA checkpoint · Zero inference overhead',
      equation: 'P_rec = 0.9·δ_id + 0.1·P_weak',
      badge: 'Final Deployment Policy'
    }
  ],

  // Section: Detailed LIBERO Atomic Perturbations (Table 2 & Table 3)
  atomic: [
    { ch: 'Obs', name: 'Blur',          base: [62.8, 1.2, 24.6, 0.0],   acmcc: [65.6, 2.0, 42.8, 3.4],   ours: [95.6, 98.2, 96.6, 93.0], sota: { cronus: 12.3, lara: 33.4, stable: 44.9, ours: 95.9 } },
    { ch: 'Obs', name: 'Rotation',      base: [67.4, 22.8, 36.0, 27.6], acmcc: [78.6, 63.4, 52.6, 36.4], ours: [96.2, 99.8, 98.0, 96.2], sota: { cronus: 28.4, lara: 60.4, stable: 62.8, ours: 97.6 } },
    { ch: 'Obs', name: 'Color jitter',  base: [73.6, 42.4, 56.8, 36.2], acmcc: [82.0, 67.8, 66.2, 44.0], ours: [94.8, 98.6, 96.8, 92.0], sota: { cronus: 82.7, lara: 86.0, stable: 91.8, ours: 95.6 } },
    { ch: 'Obs', name: 'Image shift',   base: [75.2, 14.8, 47.6, 23.0], acmcc: [82.6, 56.2, 54.8, 36.8], ours: [92.8, 94.6, 93.0, 90.8], sota: { cronus: 52.8, lara: 63.2, stable: 82.6, ours: 92.8 } },
    { ch: 'Act', name: 'Uniform',       base: [65.2, 53.0, 45.2, 22.8], acmcc: [83.4, 91.8, 78.0, 79.8], ours: [89.2, 92.4, 80.0, 81.6], sota: { cronus: 20.2, lara: 82.4, stable: 71.0, ours: 85.8 } },
    { ch: 'Act', name: 'Salt & pepper', base: [48.8, 26.2, 27.8, 13.6], acmcc: [72.2, 67.6, 36.2, 45.0], ours: [74.6, 73.4, 44.8, 46.4], sota: { cronus: 19.4, lara: 60.5, stable: 56.6, ours: 59.8 } },
    { ch: 'Act', name: 'Gaussian',      base: [27.0, 14.0, 19.0, 5.2],  acmcc: [60.0, 74.8, 52.4, 43.4], ours: [57.4, 75.0, 57.0, 50.0], sota: { cronus: 2.1,  lara: 56.5, stable: 56.3, ours: 59.9 } },
    { ch: 'Act', name: 'Impulse',       base: [60.4, 55.2, 44.6, 31.8], acmcc: [77.0, 93.0, 73.4, 71.2], ours: [79.6, 93.0, 82.4, 77.2], sota: { cronus: 1.6,  lara: 81.0, stable: 76.0, ours: 83.1 } },
    { ch: 'Env', name: 'Shadow',        base: [55.2, 12.8, 49.0, 8.6],  acmcc: [58.4, 73.4, 52.8, 10.2], ours: [94.4, 99.6, 97.0, 93.2], sota: { cronus: 0.7,  lara: 71.8, stable: 81.5, ours: 96.1 } },
    { ch: 'Env', name: 'Object occl.',  base: [15.0, 8.4, 12.8, 0.0],   acmcc: [25.0, 47.2, 10.6, 2.2],  ours: [95.0, 99.8, 94.4, 85.0], sota: { cronus: 0.1,  lara: 11.0, stable: 52.8, ours: 93.6 } }
  ],

  // Section: Compositional Perturbations (Table 4)
  compositional: [
    { ch: 'O+A', name: 'Blur + Gaussian',            short: 'BL+GN',    base: [86.8, 64.6, 75.4, 38.6], ours: [92.8, 97.8, 93.0, 86.4] },
    { ch: 'O+E', name: 'Color Jitter + Occlusion',   short: 'CJ+OC',    base: [56.0, 22.0, 22.2, 3.6],  ours: [96.6, 99.2, 94.8, 89.0] },
    { ch: 'O+E', name: 'Rotation + Shadow',          short: 'RT+SH',    base: [62.4, 19.8, 35.2, 19.8], ours: [97.2, 100.0, 97.6, 94.6] },
    { ch: 'A+E', name: 'Salt & Pepper + Occlusion',  short: 'SP+OC',    base: [76.6, 47.4, 30.6, 15.2], ours: [95.6, 97.6, 87.8, 84.0] },
    { ch: 'A+E', name: 'Uniform + Shadow',           short: 'UN+SH',    base: [90.6, 83.2, 79.8, 60.0], ours: [94.2, 98.6, 93.6, 92.0] },
    { ch: 'All', name: 'Blur + Gaussian + Shadow',   short: 'BL+GN+SH', base: [23.0, 0.2, 17.2, 0.0],   ours: [94.6, 97.4, 89.8, 88.8] },
    { ch: 'All', name: 'Rotation + Impulse + Occl.', short: 'RT+IN+OC', base: [50.4, 19.0, 15.8, 1.4],  ours: [96.8, 98.2, 92.4, 91.2] }
  ],

  // Section: Held-Out Perturbations (Table 5)
  heldout: [
    { ch: 'Obs', name: 'Partial exposure', base: [74.6, 16.6, 50.6, 16.4], ours: [94.4, 98.8, 95.6, 80.0] },
    { ch: 'Obs', name: 'Obs. salt & pepper', base: [51.0, 1.0, 16.0, 0.2], ours: [95.6, 98.6, 96.8, 82.0] },
    { ch: 'Act', name: 'Calibration bias', base: [54.8, 70.6, 46.0, 47.0], ours: [51.6, 74.7, 52.8, 48.8] },
    { ch: 'Act', name: 'Constant offset',  base: [85.0, 86.4, 66.8, 57.8], ours: [84.4, 88.2, 72.2, 62.6] },
    { ch: 'Env', name: 'Light direction',  base: [88.6, 84.2, 88.8, 64.2], ours: [95.4, 99.4, 95.4, 92.8] },
    { ch: 'Env', name: 'Light intensity',  base: [93.4, 98.2, 87.2, 78.8], ours: [94.8, 99.8, 97.0, 92.2] }
  ],

  // Section: Severity Sweep (Table supp_severity_results)
  severitySweep: [
    {
      name: 'Blur',
      param: ['9×9 / σ=3', '15×15 / σ=5', '31×31 / σ=9'],
      levels: [
        { spatial: 96.0, object: 99.8, goal: 97.2, long: 93.4, avg: 96.6 },
        { spatial: 95.6, object: 98.2, goal: 96.6, long: 93.0, avg: 95.9 },
        { spatial: 94.8, object: 99.2, goal: 95.8, long: 91.6, avg: 95.4 }
      ]
    },
    {
      name: 'Rotation',
      param: ['±20°', '±40°', '±60°'],
      levels: [
        { spatial: 96.4, object: 99.6, goal: 97.2, long: 93.0, avg: 96.6 },
        { spatial: 96.2, object: 99.8, goal: 98.0, long: 96.2, avg: 97.6 },
        { spatial: 94.6, object: 99.2, goal: 96.8, long: 91.8, avg: 95.6 }
      ]
    },
    {
      name: 'Color jitter',
      param: ['[0.05, 2.5]', '[0.02, 3.0]', '[0.00, 4.0]'],
      levels: [
        { spatial: 94.6, object: 99.6, goal: 97.2, long: 92.6, avg: 96.0 },
        { spatial: 94.8, object: 98.6, goal: 96.8, long: 92.0, avg: 95.6 },
        { spatial: 94.2, object: 98.6, goal: 95.4, long: 91.4, avg: 94.9 }
      ]
    },
    {
      name: 'Image shift',
      param: ['ratio 0.10', 'ratio 0.20', 'ratio 0.30'],
      levels: [
        { spatial: 94.2, object: 98.4, goal: 96.8, long: 93.0, avg: 95.6 },
        { spatial: 92.8, object: 94.6, goal: 93.0, long: 90.8, avg: 92.8 },
        { spatial: 90.4, object: 94.0, goal: 91.8, long: 87.8, avg: 91.0 }
      ]
    }
  ],

  // Section: Robust Objectives Comparison (Table robust_objectives)
  robustObjectives: [
    { name: 'MEE',           clean: 64.2, atomic: 32.1, ours: false },
    { name: 'Huber',         clean: 96.6, atomic: 42.5, ours: false },
    { name: 'Tukey Biweight',clean: 95.7, atomic: 43.4, ours: false },
    { name: 'Geman-McClure', clean: 97.0, atomic: 44.8, ours: false },
    { name: 'Clipped MSE',   clean: 95.2, atomic: 48.5, ours: false },
    { name: 'L1 Loss',       clean: 95.8, atomic: 50.4, ours: false },
    { name: 'AC-MCC (Ours)', clean: 97.5, atomic: 54.2, ours: true }
  ],

  // Section: Curriculum × Loss Ablation (Table curriculum_ablation)
  curriculumAblation: [
    { schedule: 'Unordered Aug.', loss: 'MSE',    clean: 93.9, perturbed: 81.2, ours: false },
    { schedule: 'Unordered Aug.', loss: 'AC-MCC', clean: 95.1, perturbed: 84.5, ours: false },
    { schedule: 'SRCT (Ours)',    loss: 'MSE',    clean: 95.3, perturbed: 84.4, ours: false },
    { schedule: 'SRCT (Ours)',    loss: 'AC-MCC', clean: 96.8, perturbed: 86.2, ours: true }
  ],

  // Section: Clean-Dominant Recovery Stage Progression (Table clean_stage_results)
  stageProgression: [
    { suite: 'Spatial', s1: 90.6, s2: 96.0, s3: 95.8 },
    { suite: 'Object',  s1: 98.4, s2: 99.0, s3: 99.6 },
    { suite: 'Goal',    s1: 94.8, s2: 94.2, s3: 97.2 },
    { suite: 'Long',    s1: 90.2, s2: 91.4, s3: 94.4 },
    { suite: 'Average', s1: 93.5, s2: 95.2, s3: 96.8 }
  ],

  // Section: Real-World Kinova Gen3 Results (Fig 5, Fig 6, Fig 7)
  realWorld: {
    overall: { base: 26.6, ours: 65.6 },
    tasks: [
      {
        id: 'task1',
        label: 'Task 1',
        title: 'Place corn onto the plate',
        type: 'Single-object manipulation',
        condition: 'Salt & Pepper Noise',
        description: 'Pick up the corn cob and place it onto the blue plate.',
        video: 'assets/video/task1_salt_pepper_low.mp4',
        poster: 'assets/img/rw_task1_video.jpg',
        videoWidth: 720,
        videoHeight: 778,
        baseAvg: 37.5,
        oursAvg: 68.8,
        breakdown: [
          { cond: 'Salt & pepper', base: 33.3, ours: 66.7 },
          { cond: 'Gaussian noise', base: 41.7, ours: 83.3 },
          { cond: 'Occlusion', base: 41.7, ours: 66.7 },
          { cond: 'Low light', base: 33.3, ours: 58.3 }
        ]
      },
      {
        id: 'task2',
        label: 'Task 2',
        title: 'Put the cube into the bowl',
        type: 'Single-object manipulation',
        condition: 'Gaussian Noise',
        description: 'Pick up the green cube and place it into the pink bowl.',
        video: 'assets/video/task2_gaussian_low.mp4',
        poster: 'assets/img/rw_task2_video.jpg',
        videoWidth: 720,
        videoHeight: 722,
        baseAvg: 31.2,
        oursAvg: 79.2,
        breakdown: [
          { cond: 'Salt & pepper', base: 25.0, ours: 75.0 },
          { cond: 'Gaussian noise', base: 33.3, ours: 91.7 },
          { cond: 'Occlusion', base: 50.0, ours: 75.0 },
          { cond: 'Low light', base: 16.7, ours: 75.0 }
        ]
      },
      {
        id: 'task3',
        label: 'Task 3',
        title: 'Transfer carrot & eggplant onto plate',
        type: 'Multi-object sequential manipulation',
        condition: 'Object Occlusion',
        description: 'Transfer the carrot and eggplant onto the plate in sequence, with a hand intermittently entering the workspace.',
        video: 'assets/video/task3_transfer_cropped.mp4',
        poster: 'assets/img/rw_task3_video.jpg',
        videoWidth: 720,
        videoHeight: 722,
        baseAvg: 16.7,
        oursAvg: 58.3,
        breakdown: [
          { cond: 'Salt & pepper', base: 16.7, ours: 50.0 },
          { cond: 'Gaussian noise', base: 25.0, ours: 58.3 },
          { cond: 'Occlusion', base: 25.0, ours: 58.3 },
          { cond: 'Low light', base: 0.0, ours: 66.7 }
        ]
      },
      {
        id: 'task4',
        label: 'Task 4',
        title: 'Stack the cola cans',
        type: 'Multi-object precision stacking',
        condition: 'Low Illumination',
        description: 'Pick up the isolated can and stack it on top of the two cans.',
        video: 'assets/video/task4_low_light.mp4',
        poster: 'assets/img/rw_task4_video.jpg',
        videoWidth: 256,
        videoHeight: 256,
        baseAvg: 20.8,
        oursAvg: 56.2,
        breakdown: [
          { cond: 'Salt & pepper', base: 16.7, ours: 66.7 },
          { cond: 'Gaussian noise', base: 16.7, ours: 58.3 },
          { cond: 'Occlusion', base: 25.0, ours: 50.0 },
          { cond: 'Low light', base: 25.0, ours: 50.0 }
        ]
      }
    ]
  }
};
