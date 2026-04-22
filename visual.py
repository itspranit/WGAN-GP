import matplotlib.pyplot as plt
labels = ['Baseline CNN\n(50 Real Boots)', 'Augmented CNN\n(+450 GAN Boots)']
accuracies = [93.05, 95.45]
plt.figure(figsize=(6, 5))
bars = plt.bar(labels, accuracies, color=['#e74c3c', '#2ecc71'], width=0.5)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f"{yval}%", ha='center', fontweight='bold')
plt.ylim(85, 100)
plt.ylabel('Classification Accuracy (%)', fontweight='bold')
plt.title('Impact of WGAN Data Augmentation on CNN Performance', fontweight='bold')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig("accuracy_chart.png", dpi=300)
print("Chart saved as 'accuracy_chart.png'. Ready for your report!")
