import assert from "node:assert/strict";
import test from "node:test";
import {
    supportsFigureTextProtection,
    supportsReferenceSkip,
} from "../src/modules/pdf2zhReferenceSkip.ts";

test("old and malformed Servers cannot activate Reference Skip", () => {
    for (const value of [
        null,
        undefined,
        1,
        "",
        [],
        {},
        { referenceSkip: "true" },
        { referenceSkip: false },
    ]) {
        assert.equal(supportsReferenceSkip(value), false);
    }
    assert.equal(
        supportsReferenceSkip({ status: "ok", referenceSkip: true }),
        true,
    );
});

test("only an explicit Server capability enables figure text protection", () => {
    for (const value of [null, [], {}, { figureTextProtection: "true" }]) {
        assert.equal(supportsFigureTextProtection(value), false);
    }
    assert.equal(
        supportsFigureTextProtection({ figureTextProtection: true }),
        true,
    );
});
