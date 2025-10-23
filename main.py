import sys
import os
import csv
import torch 
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QLabel, QTextEdit, QLineEdit, QHBoxLayout
from PyQt5.QtCore import QThread, pyqtSignal
import traceback

# Add the current directory to the path to import the modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the existing functions from the original main.py
def convert_lottery_data(file_path):
    converted_data = []
    if not os.path.exists(file_path):
        print(f"Error:{file_path} not found.")
        return None
    try:
        with open(file_path, 'r', newline='', encoding='utf-8') as file:
            csv_reader = csv.reader(file)
            # Read and display header
            header = next(csv_reader)
            print("Header:", header)
            print()
            for row_num, row in enumerate(csv_reader, 1):
                if len(row) >= 4:  # Ensure we have all required columns
                    # Extract winning numbers (remove spaces and convert to integers)
                    winning_numbers_str = row[1]  # "Winning Numbers" column
                    winning_numbers = [int(num) for num in winning_numbers_str.split()]
                    # Extract mega ball
                    mega_ball = int(row[2])  # "Mega Ball" column 
                    # Combine into 6-number entry
                    entry = winning_numbers + [mega_ball]
                    # Verify we have exactly 6 numbers
                    if len(entry) == 6:
                        converted_data.append(entry)
                    else:
                        print(f"Warning: Row {row_num} has incorrect number of elements: {entry}")
                else:
                    print(f"Warning: Row {row_num} doesn't have enough columns")
    except Exception as e:
        print(f"Error reading file: {e}")
    return converted_data

def convert_to_pytorch_tensors(data): 
    if not data: 
        print("No data to convert") 
        return None
    # Convert to numpy array first
    numpy_array = np.array(data, dtype=np.float32)
    # Convert to PyTorch tensor
    tensor = torch.tensor(numpy_array)
    print(f"Original data shape: {np.array(data).shape}")
    print(f"PyTorch tensor shape: {tensor.shape}")
    print(f"PyTorch tensor dtype: {tensor.dtype}")
    print(f"First 5 entries from tensor:")
    print(tensor[:5])
    return tensor

def prepare_training_data(tensor_data, train_ratio=0.8): 
    if tensor_data is None: 
        return None, None

    total_samples = len(tensor_data)
    train_size = int(total_samples * train_ratio)

    # TODO I think it would be better to randomly divide the set so we don't just use the newest data for the validation.
    train_data = tensor_data[:train_size]
    val_data = tensor_data[train_size:]

    print(f"Total samples: {total_samples}")
    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")

    return train_data, val_data

# Create sequences for training - predict next 6 numbers based on previous 5 entries
def create_sequences(data, sequence_length=5):
    X, y = [], []
    for i in range(len(data) - sequence_length):
        # Use previous 5 entries to predict the next entry
        seq = data[i:i + sequence_length]
        target = data[i + sequence_length]
        X.append(seq)
        y.append(target)
    
    # Convert to numpy arrays first, then to tensors
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    
    # Reshape X to be (batch_size, sequence_length * features) for the neural network
    # Each entry is 6 numbers, so we have 5 * 6 = 30 input features
    X = X.reshape(X.shape[0], -1)
    y = y.reshape(y.shape[0], -1)
    
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# Define the neural network model
class LotteryPredictor(nn.Module):
    def __init__(self, input_size=30, hidden_size=128, output_size=6):
        super(LotteryPredictor, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

def train_model(model, X_train, y_train, X_val, y_val, num_epochs=100, learning_rate=0.001):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        train_loss = criterion(outputs, y_train)
        train_loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val)
            
        train_losses.append(train_loss.item())
        val_losses.append(val_loss.item())
        
        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss.item():.4f}, Val Loss: {val_loss.item():.4f}')
    
    return train_losses, val_losses

def predict_next_entry(model, last_sequence):
    model.eval()
    with torch.no_grad():
        prediction = model(last_sequence)
    return prediction

def load_model_and_predict(model_path, last_5_results):
    # Create a model instance with the same architecture
    model = LotteryPredictor(input_size=30, hidden_size=128, output_size=6)
    
    # Load the saved model state
    model.load_state_dict(torch.load(model_path)) # map_location param removed.
    model.eval()
    
    # Convert the last 5 results to the required format
    # Each result is 6 numbers (5 winning numbers + mega ball)
    input_data = torch.tensor(last_5_results, dtype=torch.float32)
    
    # Reshape to match the expected input format (batch_size, sequence_length * features)
    # We have 5 sequences of 6 numbers each = 30 input features
    input_data = input_data.reshape(1, -1)
    
    # Make prediction
    with torch.no_grad():
        prediction = model(input_data)
    
    return prediction

def main(): 
    data = convert_lottery_data("data/Lottery_Mega_Millions_Winning_Numbers__Beginning_2002.csv")
    if data is None:
        print("Something went wrong and we have empty data")
        return
    print(data[:5])
    print(f"Found {len(data)} entries")

    # Convert to PyTorch tensor
    print("\nConverting to PyTorch tensors...")
    tensor_data = convert_to_pytorch_tensors(data)
    if tensor_data is None:
        print("Failed to convert to tensors")
        return

    # Split into training and validation sets
    print("\nSplitting data into training and validation sets...")
    train_data, val_data = prepare_training_data(tensor_data, train_ratio=0.8)

    # Create sequences for training
    print("\nCreating sequences for training...")
    X_train, y_train = create_sequences(train_data, sequence_length=5)
    X_val, y_val = create_sequences(val_data, sequence_length=5)
    
    print(f"Training sequences shape: {X_train.shape}")
    print(f"Training targets shape: {y_train.shape}")
    print(f"Validation sequences shape: {X_val.shape}")
    print(f"Validation targets shape: {y_val.shape}")
    
    # Create and train the model
    print("\nCreating and training the model...")
    model = LotteryPredictor(input_size=30, hidden_size=128, output_size=6)  # 5 entries * 6 numbers = 30 inputs
    
    # Train the model
    train_losses, val_losses = train_model(model, X_train, y_train, X_val, y_val, num_epochs=100, learning_rate=0.001)
    
    # Save the model
    torch.save(model.state_dict(), 'lottery_model.pth')
    print("\nModel saved as 'lottery_model.pth'")
    
    # Demonstrate prediction
    print("\nDemonstrating prediction with the last few entries...")
    if len(X_val) > 0:
        last_sequence = X_val[-1].unsqueeze(0)  # Get the last sequence and add batch dimension
        prediction = predict_next_entry(model, last_sequence)
        print(f"Last 5 entries: {X_val[-1]}")
        print(f"Predicted next entry: {prediction}")
        print(f"Actual next entry: {y_val[-1]}")

    # Show data structure for neural network input
    print("\nData structure for PyTorch neural network:")
    print("Each entry [num1, num2, num3, num4, num5, mega_ball] represents a 6-dimensional input")
    print("For a neural network, you would typically use:")
    print("  - Input features: 6 numbers (the 5 winning numbers + mega ball)")
    print("  - Output: Could be the next winning numbers or some prediction")

    return tensor_data, train_data, val_data

class TrainingWorker(QThread):
    # Signals to communicate with the main thread
    finished = pyqtSignal()
    error = pyqtSignal(str)
    output = pyqtSignal(str)
    
    def run(self):
        try:
            # Run the training process
            self.output.emit("Starting training process...")
            tensor_data, train_data, val_data = main()
            self.output.emit("Training completed successfully!")
            self.finished.emit()
        except Exception as e:
            error_msg = f"Error during training: {str(e)}\n{traceback.format_exc()}"
            self.error.emit(error_msg)
            self.finished.emit()


class PredictionWorker(QThread):
    # Signals to communicate with the main thread
    finished = pyqtSignal()
    error = pyqtSignal(str)
    output = pyqtSignal(str)
    
    def __init__(self, model_path, lottery_numbers):
        super().__init__()
        self.model_path = model_path
        self.lottery_numbers = lottery_numbers
    
    def run(self):
        try:
            # Run the prediction process
            self.output.emit("Making prediction...")
            prediction = load_model_and_predict(self.model_path, self.lottery_numbers)
            self.output.emit(f"Prediction: {prediction.numpy().tolist()[0]}")
            self.finished.emit()
        except Exception as e:
            error_msg = f"Error during prediction: {str(e)}\n{traceback.format_exc()}"
            self.error.emit(error_msg)
            self.finished.emit()


class MainWindow(QMainWindow):

    def start_training(self):
        # Disable button during training
        self.start_button.setEnabled(False)
        self.output_text.clear()
        
        # Create and start worker thread
        self.worker = TrainingWorker()
        self.worker.output.connect(self.append_output)
        self.worker.finished.connect(self.training_finished)
        self.worker.error.connect(self.handle_error)
        self.worker.start()
        
    def append_output(self, text):
        self.output_text.append(text)
        
    def training_finished(self):
        self.start_button.setEnabled(True)
        self.output_text.append("Training process finished.")
        
    def handle_error(self, error_msg):
        self.output_text.append(f"Error: {error_msg}")
        self.start_button.setEnabled(True)


    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lottery Predictor")
        self.setGeometry(100, 100, 800, 600)
        
        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Create widgets
        self.label = QLabel("Lottery Predictor Training")
        self.label.setStyleSheet("font-size: 18px; font-weight: bold; margin: 10px;")
        
        self.start_button = QPushButton("Start Training")
        self.start_button.setStyleSheet("font-size: 16px; padding: 10px; margin: 20px;")
        self.start_button.clicked.connect(self.start_training)
        
        self.output_text = QTextEdit()
        self.output_text.setReadOnly(True)
        self.output_text.setStyleSheet("font-family: monospace; font-size: 12px; margin: 10px;")
        
        # Add widgets to layout
        layout.addWidget(self.label)
        layout.addWidget(self.start_button)
        layout.addWidget(self.output_text)
        
        # Initialize worker
        self.worker = None
        
        # Create widgets
        self.label = QLabel("Lottery Predictor")
        self.label.setStyleSheet("font-size: 18px; font-weight: bold; margin: 10px;")
        
        # Input section for lottery numbers
        input_layout = QVBoxLayout()
        input_label = QLabel("Enter 5 sets of lottery numbers (6 numbers each):")
        input_label.setStyleSheet("font-size: 14px; font-weight: bold; margin: 10px;")
        input_layout.addWidget(input_label)
        
        self.number_inputs = []
        for i in range(5):
            row_layout = QHBoxLayout()
            row_label = QLabel(f"Set {i+1}:")
            row_label.setStyleSheet("font-size: 12px; margin: 5px;")
            row_layout.addWidget(row_label)
            
            inputs = []
            for j in range(6):
                line_edit = QLineEdit()
                line_edit.setPlaceholderText(f"Number {j+1}")
                line_edit.setFixedWidth(50)
                line_edit.setStyleSheet("margin: 5px;")
                inputs.append(line_edit)
                row_layout.addWidget(line_edit)
            
            input_layout.addLayout(row_layout)
            self.number_inputs.append(inputs)
        
        layout.addLayout(input_layout)
        
        # Prediction button
        self.predict_button = QPushButton("Predict Next Numbers")
        self.predict_button.setStyleSheet("font-size: 16px; padding: 10px; margin: 20px;")
        self.predict_button.clicked.connect(self.make_prediction)
        
        # Result display
        self.result_label = QLabel("Prediction Result:")
        self.result_label.setStyleSheet("font-size: 14px; font-weight: bold; margin: 10px;")
        
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setStyleSheet("font-family: monospace; font-size: 12px; margin: 10px; height: 100px;")
        
        # Add widgets to layout
        layout.addWidget(self.label)
        layout.addLayout(input_layout)
        layout.addWidget(self.predict_button)
        layout.addWidget(self.result_label)
        layout.addWidget(self.result_text)
        
        # Initialize worker
        self.worker = None
        
    def make_prediction(self):
        # Collect user input
        lottery_numbers = []
        try:
            for i, inputs in enumerate(self.number_inputs):
                numbers = []
                for j, line_edit in enumerate(inputs):
                    text = line_edit.text().strip()
                    if text == "":
                        raise ValueError(f"Set {i+1}, Number {j+1} is empty")
                    numbers.append(int(text))
                lottery_numbers.append(numbers)
            
            # Disable button during prediction
            self.predict_button.setEnabled(False)
            self.result_text.clear()
            
            # Create and start worker thread
            self.worker = PredictionWorker("lottery_model.pth", lottery_numbers)
            self.worker.output.connect(self.append_output)
            self.worker.finished.connect(self.prediction_finished)
            self.worker.error.connect(self.handle_error)
            self.worker.start()
            
        except ValueError as e:
            self.result_text.append(f"Error: {str(e)}")
            self.predict_button.setEnabled(True)
        except Exception as e:
            self.result_text.append(f"Error: {str(e)}")
            self.predict_button.setEnabled(True)
    
    def append_output(self, text):
        self.result_text.append(text)
        
    def prediction_finished(self):
        self.predict_button.setEnabled(True)
        
    def handle_error(self, error_msg):
        self.result_text.append(f"Error: {error_msg}")
        self.predict_button.setEnabled(True)


def main_app():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main_app()