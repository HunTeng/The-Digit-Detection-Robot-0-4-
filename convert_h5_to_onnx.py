print(">>> Evaluating on test set...")
test_loss, test_acc = model.evaluate(test_gen)
print(f"\nTest accuracy: {test_acc:.4f}, test loss: {test_loss:.4f}")

import numpy as np
from sklearn.metrics import classification_report, average_precision_score

print(">>> Predicting on test set for classification report & mAP...")
test_gen.reset()

y_prob = model.predict(test_gen)
y_pred = np.argmax(y_prob, axis=1)
y_true = test_gen.classes

class_indices = test_gen.class_indices
idx_to_class = {v: k for k, v in class_indices.items()}
class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

print(">>> Classification report:")
print(classification_report(y_true, y_pred, target_names=class_names))
