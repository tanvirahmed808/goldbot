# PyTorch training loop: asaan samajh (Part 6 ke asal numbers ke saath)

Script: `volatility_nn.py`. PyTorch 2.16.0+cpu. Network: 31 inputs -> 32 -> 16 -> 1 output, kul 1,569 weights.

## Training loop ka har hissa kya karta hai

1. **Dataset** (`CandleDataset`): PyTorch ko do baatein batata hai: kitni rows hain, aur row number i kaise nikalni hai (31 features + 1 target).
2. **DataLoader**: rows ko 256 ke batches mein deta hai. `shuffle=True` sirf training set par hai, taake har epoch mein tarteeb nayi ho. Validation kabhi shuffle nahi hoti.
3. **`model.train()`**: training mode. Dropout chalu, yani har batch mein 10% units random band.
4. **Forward pass** (`model(features_batch)`): batch network se guzarta hai aur prediction nikalti hai.
5. **Loss** (`MSELoss`): ek number jo batata hai prediction kitni ghalat hai. Target standardise hai, is liye loss 1.0 ka matlab "hamesha ausat bol do" jitna bura.
6. **`optimizer.zero_grad()`**: pichle batch ke gradients saaf karta hai. Yeh na ho to PyTorch naye gradients purane mein jama karta rehta hai.
7. **`loss.backward()`**: backpropagation. Har weight ke liye nikalta hai ke usay thora badalne se loss kitna badlega (gradient).
8. **`optimizer.step()`**: Adam har weight ko us taraf chhota qadam deta hai jahan loss kam ho (learning rate 0.001).
9. **`model.eval()` + `torch.no_grad()`**: validation ke liye. Dropout band, gradients band. Validation rows se kuch seekha nahi jata, sirf naapa jata hai.
10. **Best weights save**: jab validation loss naya record banaye to `state_dict()` ki copy rakh lete hain. Aakhir mein `load_state_dict()` wohi weights wapas lata hai.

Ek epoch = training rows par ek poora chakkar. Aakhri fold mein 40,595 training rows thin, yani har epoch mein 159 batches aur 159 baar weights update.

## Aakhri fold ka loss curve kya dikhata hai (`data/nn_loss_curve.png`)

| Seed | Epochs chale | Best epoch | Training loss: epoch 1 -> best -> aakhri | Validation loss: epoch 1 -> best -> aakhri | Test MAE |
|---|---|---|---|---|---|
| 42 | 7 | 2 | 0.697 -> 0.584 -> 0.514 | 0.633 -> 0.614 -> 0.617 | 0.3625 |
| 43 | 32 | 27 | 0.716 -> 0.463 -> 0.460 | 0.653 -> 0.549 -> 0.560 | 0.3559 |
| 44 | 8 | 3 | 0.694 -> 0.553 -> 0.500 | 0.627 -> 0.602 -> 0.605 | 0.3605 |

- Training loss har epoch girta hai: network training rows par behtar hota jata hai.
- Validation loss pehle girta hai, phir ruk jata hai ya upar neeche hota hai. Asal imtihaan yahi hai, kyun ke in rows se network ne kuch nahi seekha.
- Validation loss training loss se upar hai: validation aakhri 10% waqt hai (zyada volatile daur), aur naye data par model hamesha thora kamzor hota hai.

## Early stopping ne overfitting kaise roki

Seed 42 mein epoch 2 ke baad training loss 0.584 se 0.514 tak girta raha, lekin validation loss 0.614 se behtar na hua (0.616, 0.625, 0.630, 0.626, 0.617). Network training rows par behtar ho raha tha, naye data par nahi: yeh overfitting ki shuruaat hai. 5 epochs bina behtari ke training ruk gayi aur epoch 2 ke weights wapas aa gaye.

Poore run mein 36 mein se 36 networks 50 epochs se pehle ruke (7 se 42 epochs, median 25). Ausat train MAE 0.318, validation 0.331, test 0.336: teeno qareeb hain, yani overfitting halki rahi.

Imaandari ki baat: isi fold mein seed 43 epoch 27 tak behtar hota raha (validation 0.549) aur test par bhi behtar nikla (0.3559 vs 0.3625). Yani seed 42 shayad jaldi ruk gaya. Validation loss shor wala hota hai aur patience 5 kabhi kam parta hai. Setting pehle se tay thi, is liye nahi badli.
