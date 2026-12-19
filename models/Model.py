import torch
import torch.nn as nn


class TransformerBinaryClassifier(nn.Module):
    def __init__(self, feature_dim=19, embed_dim=64, num_heads=4, num_layers=2, hidden_dim=128, dropout=0.1):
        super(TransformerBinaryClassifier, self).__init__()

        # Embedding layer to project the 19-dimensional input features to `embed_dim`
        self.embedding = nn.Linear(feature_dim, embed_dim)

        # Transformer Encoder with batch_first=True to keep batch as the first dimension
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=hidden_dim,
                                                   dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Attention pooling layer
        self.attention_weight = nn.Parameter(torch.randn(embed_dim))

        # Classification head
        self.fc_out = nn.Linear(embed_dim, 2)  # Binary classification, outputting a single logit

        # Sigmoid activation for binary classification probability
        self.sigmoid = nn.Sigmoid()

        self.m = nn.GELU()

    def forward(self, x):
        # x shape: (batch_size, sequence_length, feature_dim) -> (batch_size, sequence_length, embed_dim)
        x = self.m(self.embedding(x))

        # Pass through the transformer encoder with batch as the first dimension
        x = self.transformer_encoder(x)  # Output shape: (batch_size, sequence_length, embed_dim)

        # # Attention pooling to reduce sequence length dimension
        # attention_scores = torch.matmul(x, self.attention_weight)  # (batch_size, sequence_length)
        # attention_weights = torch.softmax(attention_scores, dim=1).unsqueeze(-1)  # (batch_size, sequence_length, 1)
        #
        # # Weighted sum of the sequence using attention weights
        # x = (x * attention_weights).sum(dim=1)  # (batch_size, embed_dim)

        # Global average pooling to reduce sequence length dimension
        x = x.mean(dim=1)  # (batch_size, embed_dim)

        # Final classification layer
        logits = self.fc_out(self.m(x))
        out = logits
        # out = self.sigmoid(logits)  # Apply sigmoid for binary classification
        return out

class FrequencyBranch(nn.Module):
    def __init__(self, input_dim, seq_len, d_model, num_filters, kernel_size, nhead, num_layers, dropout):
        super(FrequencyBranch, self).__init__()
        # Learnable convolutional filters for frequency representation
        self.conv1d = nn.Conv1d(in_channels=input_dim,
                                out_channels=num_filters,
                                kernel_size=kernel_size,
                                stride=1,
                                padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(num_filters, d_model)
        self.positional_encoding = nn.Parameter(torch.zeros(1, seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, 2)  # Binary classification, outputting a single logit
        self.m = nn.GELU()
    def forward(self, x):
        # Transpose for Conv1D (batch_size, input_dim, seq_len)
        x = x.transpose(1, 2)
        x = self.conv1d(x)
        x = self.relu(x)
        # Transpose back and project
        x = x.transpose(1, 2)
        x = self.fc(x)
        # Add positional encoding
        x = x + self.positional_encoding[:, :x.size(1), :]
        # Process with Transformer
        x = self.transformer(x)
        # Pooling over sequence
        x = torch.mean(x, dim=1)
        x = self.fc_out(self.m(x))

        return x


class SpectrogramEmbedding(nn.Module):
    def __init__(self, input_dim=19, seq_len=100, d_model=256,  nhead=4, num_layers=2, dropout=0):
        super(SpectrogramEmbedding, self).__init__()

        self.fc = nn.Linear(input_dim, d_model)
        self.relu = nn.ReLU()

        self.positional_encoding = nn.Parameter(torch.zeros(1, seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, 2)  # Binary classification, outputting a single logit
        self.m = nn.GELU()

    def forward(self, x):
        """
        Apply Fourier Transform to extract frequency features.
        Args:
            x (Tensor): Input of shape (batch_size, seq_len, input_dim).
        Returns:
            Tensor: Frequency domain representation (batch_size, seq_len, d_model).
        """
        # Transpose for FFT (batch_size, input_dim, seq_len)
        x = x.transpose(1, 2)

        # Apply Fourier Transform
        freq_domain = torch.fft.fft(x, dim=-1).abs()  # Take magnitude
        # print('freq_domain.size0:', freq_domain.size())

        # Transpose back and project
        freq_domain = freq_domain.transpose(1, 2)  # Shape: (batch_size, seq_len, input_dim)

        # print('freq_domain.size:', freq_domain.size())

        x = self.fc(freq_domain)  # Shape: (batch_size, seq_len, d_model)

        x = self.relu(x)

        x = x + self.positional_encoding[:, :x.size(1), :]
        x = self.transformer(x)
        x = torch.mean(x, dim=1)
        x = self.fc_out(self.m(x))
        return x
class LSTMBinaryClassifier(nn.Module):
    def __init__(self, feature_dim=19, hidden_dim=64, num_layers=2, dropout=0.):
        super(LSTMBinaryClassifier, self).__init__()

        # Embedding layer to project the 19-dimensional input features to `hidden_dim`
        self.embedding = nn.Linear(feature_dim, hidden_dim)

        # LSTM layer
        self.lstm = nn.LSTM(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=num_layers,
                            batch_first=True, dropout=dropout, bidirectional=False)

        self.layer_norm = nn.LayerNorm(hidden_dim)

        # Classification head
        self.fc_out = nn.Linear(hidden_dim, 2)
        self.fc1 = nn.Linear(hidden_dim*2, hidden_dim)
        self.relu = nn.ReLU()
        # Sigmoid activation for binary classification probability
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch_size, sequence_length, feature_dim)
        x = self.embedding(x)  # (batch_size, sequence_length, hidden_dim)

        # Pass through the LSTM layer
        x, _ = self.lstm(x)  # LSTM output (batch_size, sequence_length, hidden_dim)

        # Use the final hidden state from the last LSTM layer as the sequence representation
        # x = x[:, -1, :]  # Extract the last time step (batch_size, hidden_dim)
        x = x.mean(dim=1)  # (batch_size, embed_dim)
        # x = self.layer_norm(x[:, -1, :])  # Apply normalization to last time step output

        # Final classification layer
        # logits = self.fc_out(self.relu(self.fc1(x)))
        logits = self.fc_out(x)

        # out = self.sigmoid(logits)  # Apply sigmoid
        # for binary classification
        out = logits
        return out

import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class EEGNet(nn.Module):
    def __init__(self, n_channels=19, n_classes=2, sampling_rate=50):
        super(EEGNet, self).__init__()

        # Temporal Convolution
        self.firstconv = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(1, 16), stride=(1, 1), padding=(0, 8), bias=False),
            nn.BatchNorm2d(8)
        )

        # Depthwise Convolution
        self.depthwiseConv = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=(n_channels, 1), stride=(1, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(0.25)
        )

        # Separable Convolution
        self.separableConv = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=(1, 8), stride=(1, 1), padding=(0, 4), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(0.25)
        )

        # Fully Connected Layer
        # Corrected feature size calculation after separableConv
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 12, n_classes)  # 16 channels * 12 (final time dimension size)
        )

    def forward(self, x):
        x = self.firstconv(x)
        x = self.depthwiseConv(x)
        x = self.separableConv(x)
        x = self.classifier(x)
        return x


def calculate_model_size(model):
    # Get the total number of parameters in the model
    total_params = sum(p.numel() for p in model.parameters())

    # Calculate the size in bytes
    model_size_bytes = total_params * 4  # Assuming 32-bit (4 bytes) for each parameter (float32)

    # Convert bytes to megabytes
    model_size_mb = model_size_bytes / (1024 ** 2)

    return model_size_mb, total_params



# Recurrent controls mirror the supplied LSTM embedding and mean pooling.
class RecurrentBaseline(nn.Module):
    def __init__(self, kind="GRU", bidirectional=False, feature_dim=19, hidden_dim=64, num_layers=2, dropout=0.):
        super().__init__()
        self.embedding=nn.Linear(feature_dim,hidden_dim)
        self.rnn=getattr(nn,kind)(hidden_dim,hidden_dim,num_layers,batch_first=True,bidirectional=bidirectional,dropout=dropout if num_layers>1 else 0.)
        self.fc_out=nn.Linear(hidden_dim*(2 if bidirectional else 1),2)
    def forward(self,x):
        z,_=self.rnn(self.embedding(x))
        return self.fc_out(z.mean(dim=1))

class BiLSTMBinaryClassifier(RecurrentBaseline):
    def __init__(self,**kw): super().__init__(kind="LSTM",bidirectional=True,**kw)
class GRUBinaryClassifier(RecurrentBaseline):
    def __init__(self,**kw): super().__init__(kind="GRU",**kw)
class BiGRUBinaryClassifier(RecurrentBaseline):
    def __init__(self,**kw): super().__init__(kind="GRU",bidirectional=True,**kw)
