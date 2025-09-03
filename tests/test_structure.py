#!/usr/bin/env python3
"""
Dual dataset compatibility test for the reorganized project structure.
"""

def test_imports():
    """Test that we can import from the new folder structure."""
    print("Testing imports from reorganized structure...")

    try:
        # Test data_prep imports
        from data_prep.data_prep_adult import prepare_adult_data
        from data_prep.data_prep import prepare_bank_data
        print("✅ Data prep imports successful")

        # Test a quick data load
        train_loader, val_loader, num_features, data_info = prepare_adult_data(batch_size=32)
        print(f"✅ Adult data: {num_features} features, {data_info['num_classes']} classes")

        train_loader, val_loader, num_features, data_info = prepare_bank_data(batch_size=32)
        print(f"✅ Bank data: {num_features} features, binary classification")

        return True

    except Exception as e:
        print(f"❌ Import test failed: {e}")
        return False


def main():
    """Main test function."""
    print("============================================================")
    print("PROJECT STRUCTURE REORGANIZATION TEST")
    print("============================================================")

    success = test_imports()

    if success:
        print("\n🎉 PROJECT STRUCTURE TEST PASSED!")
        print("The reorganized structure is working correctly.")
    else:
        print("\n⚠️ PROJECT STRUCTURE TEST FAILED!")
        print("There are issues with the reorganized structure.")

    return success


if __name__ == "__main__":
    main()
