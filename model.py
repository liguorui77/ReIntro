import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel


class EmoModel(nn.Module):
    def __init__(self, hiddendim, statedim, elnum):
        super().__init__()
        self.hid2state = nn.Linear(hiddendim + statedim, statedim)
        self.state2prob = nn.Linear(statedim, elnum)

    def forward(self, sen_vec, prev_state_vec, training, dropout):
        inp = torch.cat([sen_vec, prev_state_vec], dim=1)
        outp = F.dropout(torch.tanh(self.hid2state(inp)), p=dropout, training=training)
        prob = F.softmax(self.state2prob(outp), dim=1)
        return outp, prob


class CauModel(nn.Module):
    def __init__(self, hiddendim, statedim):
        super().__init__()
        self.hid2state = nn.Linear(hiddendim * 2 + statedim + 50, statedim)
        self.state2prob = nn.Linear(statedim, 2)

    def forward(self, pair_vec, prev_state_vec, pos_vec, training, dropout):
        inp = torch.cat([pair_vec, prev_state_vec, pos_vec], dim=1)
        outp = F.dropout(torch.tanh(self.hid2state(inp)), p=dropout, training=training)
        prob = F.softmax(self.state2prob(outp), dim=1)
        return outp, prob


class CachedSelfAttnLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 3072, dropout: float = 0.1,
                 window_size: int = 8, summary_momentum: float = 0.9, summary_mode: str = 'ema'):
        super().__init__()
        assert d_model % nhead == 0, "Model dimension must be divisible by attention head number"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.window_size = window_size
        self.summary_momentum = summary_momentum
        self.summary_mode = summary_mode
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model)
        self.w_v = nn.Linear(d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        # 归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.summary_query = nn.Parameter(torch.randn(self.head_dim))

    def _split_heads(self, x):
        B, S, E = x.shape
        x = x.view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        return x

    def _merge_heads(self, x):
        B, H, S, D = x.shape
        x = x.transpose(1, 2).contiguous().view(B, S, H * D)
        return x




class HierarchicalIncrementalBERT(nn.Module):
    def __init__(self, decomposed_layers=8, assist_layers=8, full_layers=4,
                 assist_window: int = 8, summary_momentum: float = 0.9,
                 upper_window: int = 8, upper_summary_momentum: float = 0.9,
                 summary_mode: str = 'ema'):
        super().__init__()
        self.decomposed_layers = decomposed_layers
        self.assist_layers = assist_layers
        self.full_layers = full_layers
        self.assist_window = assist_window
        self.summary_momentum = summary_momentum
        self.upper_window = upper_window
        self.upper_summary_momentum = upper_summary_momentum
        self.summary_mode = summary_mode
        self.hidden_size = 768

        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
        self.bert = AutoModel.from_pretrained("bert-base-cased")

        
        self.lower_layers = nn.ModuleList([
            CachedSelfAttnLayer(
                d_model=self.hidden_size,
                nhead=12,
                dim_feedforward=3072,
                dropout=0.1,
                window_size=self.assist_window,
                summary_momentum=self.summary_momentum,
                summary_mode=self.summary_mode
            ) for _ in range(decomposed_layers)
        ])

       
        self.upper_layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.hidden_size,
                nhead=12,
                dim_feedforward=3072,
                batch_first=True
            ), num_layers=full_layers
        )
        self.upper_summary_query = nn.Parameter(torch.randn(self.hidden_size))

        
        self.k_outputs = []
        self.assist_kv_caches = [None] * self.assist_layers
        self.upper_summary = None
        self.upper_recent_k = []
        self.upper_recent_last_outputs = []
        self.upper_frozen_outputs = []

    def encode_sentence(self, text, device):
        inputs = self.tokenizer([text], padding=True, truncation=True, return_tensors='pt').to(device)
        return self.bert(**inputs).last_hidden_state[:, 0, :]



class Model(nn.Module):
    def __init__(self, elnum, args):
        super().__init__()
        self.statedim = getattr(args, "statedim", 128)
        self.dropout = getattr(args, "dropout", 0.5)
        self.clsmode = getattr(args, "clsmode", "lstm")

        
        self.hier_bert = HierarchicalIncrementalBERT(
            decomposed_layers=getattr(args, "decomposed_layers", 8),
            assist_layers=getattr(args, "assist_layers", 8),
            full_layers=getattr(args, "full_layers", 4),
            assist_window=getattr(args, "assist_window", 8),
            summary_momentum=getattr(args, "assist_summary_momentum", 0.9),
            upper_window=getattr(args, "upper_window", 8),
            upper_summary_momentum=getattr(args, "upper_summary_momentum", 0.9),
            summary_mode=getattr(args, "summary_mode", "ema")
        )

        self.posvector = nn.Embedding(getattr(args, "max_doc_len", 128) * 2, 50)
        self.top2bot = nn.Linear(self.statedim, self.statedim)
        self.bot2top = nn.Linear(self.statedim, self.statedim)

        if self.clsmode == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(d_model=1536, nhead=12, dim_feedforward=4096)
            self.pairencmodule = nn.TransformerEncoder(encoder_layer, num_layers=1)
            self.pair_pos = nn.Embedding(getattr(args, "max_doc_len", 128), 1536)
            self.topModel = EmoModel(768, self.statedim, elnum)
            self.cauModel = CauModel(768, self.statedim)
            self.sentproj = nn.Identity()
        else:
            self.pairencmodule = nn.LSTM(input_size=4 * self.hidden_size, hidden_size=2 * self.statedim, bidirectional=True)
            self.topModel = EmoModel(2 * self.statedim, self.statedim, elnum)
            self.cauModel = CauModel(2 * self.statedim, self.statedim)
            self.sentproj = nn.Linear(768, 2 * self.statedim)


        self.pair_local_window = getattr(args, "pair_local_window", 8)
        self.pair_use_segments = getattr(args, "pair_use_segments", True)
        self.pair_chunk_size = getattr(args, "pair_chunk_size", 8)
        self.pair_top_segments = getattr(args, "pair_top_segments", 1)
        self.pair_segment_top_candidates = getattr(args, "pair_segment_top_candidates", 3)