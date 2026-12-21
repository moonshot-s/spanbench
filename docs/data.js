const study = {
 "2": {
  "n": 135,
  "sources": 114,
  "counts": [
   89,
   98,
   86,
   94,
   103
  ],
  "interval": [
   -3.6,
   15.1
  ],
  "gap": 5.9,
  "wins": 27,
  "losses": 19,
  "masks": {
   "dreamcoder": [
    26,
    17,
    20,
    0
   ],
   "base_joint": [
    26,
    19,
    20,
    0
   ]
  }
 },
 "4": {
  "n": 94,
  "sources": 78,
  "counts": [
   64,
   48,
   34,
   61,
   71
  ],
  "interval": [
   17.4,
   40.4
  ],
  "gap": 28.7,
  "wins": 32,
  "losses": 5,
  "masks": {
   "dreamcoder": [
    38,
    30,
    30,
    5
   ],
   "base_joint": [
    38,
    23,
    24,
    0
   ]
  }
 },
 "8": {
  "n": 29,
  "sources": 27,
  "counts": [
   21,
   1,
   6,
   21,
   25
  ],
  "interval": [
   29.6,
   70.4
  ],
  "gap": 51.7,
  "wins": 16,
  "losses": 1,
  "masks": {
   "dreamcoder": [
    29,
    21,
    29,
    0
   ],
   "base_joint": [
    29,
    21,
    22,
    0
   ]
  }
 },
 "example": {
  "separate": [
   "triangle",
   "triangle",
   "triangle",
   "triangle",
   "triangle[n]",
   "n",
   "triangle[n]",
   "triangle[n][i][j]"
  ],
  "joint": [
   "s",
   "s",
   "s",
   "s",
   "s",
   "s",
   "s",
   "s"
  ],
  "copy": [
   "triangle",
   "triangle",
   "triangle",
   "triangle",
   "triangle",
   "triangle",
   "triangle",
   "triangle"
  ],
  "fs": [
   "2D_list",
   "2D_list",
   "2D_list",
   "2D_list",
   "2D_list",
   "2D_list",
   "2D_list",
   "2D_list"
  ],
  "ft": [
   "triangle",
   "triangle",
   "triangle",
   "triangle",
   "triangle",
   "triangle",
   "triangle",
   "triangle"
  ]
 },
 "canvas": {
  "dev": {
   "1": {
    "n": 35,
    "sources": 30,
    "fs": 21,
    "ft": 0,
    "fs_only": 21,
    "ft_only": 0,
    "fs_slots": 3,
    "ft_slots": 8,
    "lo": -77.7778,
    "hi": -42.5,
    "pct": -60.0,
    "holm": 1.33514404296875e-05
   },
   "2": {
    "n": 26,
    "sources": 22,
    "fs": 17,
    "ft": 20,
    "fs_only": 0,
    "ft_only": 3,
    "fs_slots": 3,
    "ft_slots": 4,
    "lo": 0.0,
    "hi": 25.0,
    "pct": 11.5385,
    "holm": 1.0
   },
   "4": {
    "n": 38,
    "sources": 35,
    "fs": 30,
    "ft": 30,
    "fs_only": 5,
    "ft_only": 5,
    "fs_slots": 3,
    "ft_slots": 2,
    "lo": -16.2162,
    "hi": 16.2162,
    "pct": 0.0,
    "holm": 1.0
   },
   "8": {
    "n": 29,
    "sources": 27,
    "fs": 21,
    "ft": 29,
    "fs_only": 0,
    "ft_only": 8,
    "fs_slots": 3,
    "ft_slots": 1,
    "lo": 12.9032,
    "hi": 44.4444,
    "pct": 27.5862,
    "holm": 0.0390625
   }
  },
  "held": {
   "1": {
    "n": 4,
    "sources": 3,
    "fs": 2,
    "ft": 0,
    "fs_only": 2,
    "ft_only": 0,
    "fs_slots": 3,
    "ft_slots": 8,
    "lo": -100.0,
    "hi": 0.0,
    "pct": -50.0,
    "holm": 1.0
   },
   "2": {
    "n": 213,
    "sources": 70,
    "fs": 153,
    "ft": 133,
    "fs_only": 32,
    "ft_only": 12,
    "fs_slots": 3,
    "ft_slots": 4,
    "lo": -15.4869,
    "hi": -3.8091,
    "pct": -9.3897,
    "holm": 0.01870684325695038
   },
   "4": {
    "n": 24,
    "sources": 21,
    "fs": 17,
    "ft": 20,
    "fs_only": 2,
    "ft_only": 5,
    "fs_slots": 3,
    "ft_slots": 2,
    "lo": -4.1667,
    "hi": 31.8182,
    "pct": 12.5,
    "holm": 1.0
   }
  }
 },
 "performance": {
  "dev": [
   [
    "Dream-Coder · one run",
    "508",
    "1000",
    "50.8",
    "1.17",
    "64.0"
   ],
   [
    "Dream-Coder · remasking",
    "522",
    "1000",
    "52.2",
    "2.61",
    "157.0"
   ],
   [
    "Qwen base · sequential FIM",
    "407",
    "1000",
    "40.7",
    "1.45",
    "77.8"
   ],
   [
    "Qwen base · separate JSON",
    "422",
    "1000",
    "42.2",
    "1.32",
    "72.0"
   ],
   [
    "Qwen base · joint JSON",
    "658",
    "1000",
    "65.8",
    "0.61",
    "31.9"
   ],
   [
    "Qwen Instruct · joint JSON",
    "668",
    "1000",
    "66.8",
    "0.65",
    "29.2"
   ],
   [
    "Qwen Instruct · repair",
    "846",
    "1000",
    "84.6",
    "1.25",
    "52.7"
   ]
  ],
  "held": [
   [
    "Dream-Coder · one run",
    "394",
    "755",
    "52.2",
    "1.20",
    "64.0"
   ],
   [
    "Dream-Coder · remasking",
    "404",
    "755",
    "53.5",
    "2.57",
    "154.3"
   ],
   [
    "Qwen base · sequential FIM",
    "376",
    "755",
    "49.8",
    "1.14",
    "51.5"
   ],
   [
    "Qwen Instruct · joint JSON",
    "524",
    "755",
    "69.4",
    "0.53",
    "24.6"
   ],
   [
    "Qwen Instruct · repair",
    "682",
    "755",
    "90.3",
    "1.08",
    "38.9"
   ]
  ]
 },
 "edits": {
  "patch": [
   89,
   86,
   86,
   102
  ],
  "rewrite": [
   98,
   4,
   53,
   9
  ],
  "target": [
   95,
   0,
   95,
   0
  ]
 },
 "repair": {
  "3": {
   "counts": [
    [
     6,
     25,
     26,
     26
    ],
    [
     21,
     24,
     24,
     24
    ],
    [
     21,
     22,
     23,
     23
    ]
   ],
   "attempts": [
    56,
    35,
    34
   ],
   "only": [
    6,
    5
   ],
   "holm": 1.0
  },
  "1": {
   "counts": [
    [
     6,
     25,
     26,
     26
    ],
    [
     22,
     24,
     24,
     24
    ],
    [
     29,
     29,
     29,
     29
    ]
   ],
   "attempts": [
    57,
    34,
    29
   ],
   "only": [
    0,
    5
   ],
   "holm": 0.125
  }
 }
};
