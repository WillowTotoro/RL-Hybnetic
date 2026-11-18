// TLV493D — streams calibrated Bx,By,Bz [mT] as CSV at 115200 baud.
// Arduino targets 20 Hz; Python records every complete sample.
//
// Library: "TLV493D-A1B6" by Infineon (Library Manager)
// Wiring:  SDA → A4, SCL → A5 (Uno/Nano)
//          VCC → 3.3 V,  GND → GND

#include <Wire.h>
#include <Tlv493d.h>

Tlv493d sensor;

static const unsigned long SAMPLE_PERIOD_MS = 50;
static const uint8_t ERRORS_BEFORE_RECOVERY = 3;
static uint8_t consecutiveErrors = 0;
static unsigned long busErrors = 0, frameErrors = 0, recoveries = 0;

// Clock out a stuck I2C bus (e.g. sensor holding SDA low mid-transaction).
// Standard recovery per NXP UM10204: toggle SCL up to 9 times looking for
// SDA to release, then issue a manual STOP condition.
void recoverI2cBus() {
    pinMode(SDA, INPUT_PULLUP);
    pinMode(SCL, OUTPUT);

    for (uint8_t i = 0; i < 9; i++) {
        if (digitalRead(SDA)) break;  // SDA released, bus is free
        digitalWrite(SCL, LOW);
        delayMicroseconds(5);
        digitalWrite(SCL, HIGH);
        delayMicroseconds(5);
    }

    // Manual STOP: SDA low->high while SCL is high.
    pinMode(SDA, OUTPUT);
    digitalWrite(SDA, LOW);
    delayMicroseconds(5);
    digitalWrite(SCL, HIGH);
    delayMicroseconds(5);
    digitalWrite(SDA, HIGH);
    delayMicroseconds(5);
}

void configureSensor() {
    sensor.begin();
    // begin() also initializes Wire; apply bus settings afterwards.
    Wire.setClock(100000);
    Wire.setWireTimeout(3000, true);
    sensor.disableInterrupt();
    sensor.setAccessMode(Tlv493d::MASTERCONTROLLEDMODE);
    delay(sensor.getMeasurementDelay());
    sensor.updateData();  // prime the following conversion
    delay(sensor.getMeasurementDelay());
}

// Recover persistent reported errors, not identical field values.
void reinitSensor() {
    sensor.end();
    recoverI2cBus();
    delay(20);
    configureSensor();
    consecutiveErrors = 0;
    ++recoveries;
    // Diagnostic lines are ignored by the Python CSV sample parser.
    Serial.print(F("# recovery=")); Serial.print(recoveries);
    Serial.print(F(" bus_errors=")); Serial.print(busErrors);
    Serial.print(F(" frame_errors=")); Serial.println(frameErrors);
}

void setup() {
    Serial.begin(115200);
    Wire.begin();
    Wire.setWireTimeout(3000, true);  // also protect initial sensor setup
    configureSensor();
    Serial.println(F("# TLV493D master-controlled, target 20 Hz"));
}

void loop() {
    const unsigned long started = millis();
    const Tlv493d_Error_t error = sensor.updateData();
    if (error != TLV493D_NO_ERROR) {
        if (error == TLV493D_BUS_ERROR) ++busErrors;
        else ++frameErrors;
        // A transient frame error need not indicate a stuck bus. Skip the
        // invalid sample and let the next conversion complete before retrying.
        if (++consecutiveErrors >= ERRORS_BEFORE_RECOVERY) reinitSensor();
        delay(SAMPLE_PERIOD_MS);
        return;
    }
    consecutiveErrors = 0;

    float bx = sensor.getX();
    float by = sensor.getY();
    float bz = sensor.getZ();

    // Identical quantized values are valid in steady fields; they do not
    // prove a freeze. Recovery uses reported communication/frame errors.

    Serial.print(bx, 4);
    Serial.print(',');
    Serial.print(by, 4);
    Serial.print(',');
    Serial.println(bz, 4);

    const unsigned long elapsed = millis() - started;
    if (elapsed < SAMPLE_PERIOD_MS) delay(SAMPLE_PERIOD_MS - elapsed);
}
