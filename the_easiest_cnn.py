import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels = 1, #1 channel giris
            out_channels=8, #8 farklı filtre
            kernel_size=3  #3x3 pencere
            #8 farklı bakış açısı
        )
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(8 * 111 * 111, 2)

#verinin yol haritası forward
    def forward(self, x):#x: modele verdiğin görüntü(shape:N, C, H, W) 1, 1, 224, 224
        x = self.conv(x)#CONVOLUTİON UYGULANIR, 1, 8, 222, 222 olur,çünkü kernel 3x3
        x = self.pool(x)#pooling uygulanır boyut küçülür, 1, 8, 111, 111
        x = x.view(x.size(0), -1) #flatten(düzleştirme-> 1, 8*111*111)
        x = self.fc(x)#karar verme katmanı inme var yok?(1, 2)
        return x #modelin çıktısı